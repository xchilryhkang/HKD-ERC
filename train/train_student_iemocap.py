import os
import sys
import time
import argparse
import datetime
import copy

import numpy as np
import torch
import torch.optim as optim

# Make the repo root importable so `src` / `train` resolve from any cwd.
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import path
from src.utils import (
    compute_class_weights,
    Logger, get_loaders, build_model, load_teacher_checkpoint, save_student_checkpoint, make_optimizer, set_seed
)
from src.losses.loss import MaskedCELoss
from src.losses.kd_losses import (
    MaskedKLLoss, PrototypeRelationLoss, SinkhornOTLoss, compute_ot_cost_matrix, NodeRelationLoss
)
from train.train_student import (compute_teacher_prototypes, train_or_eval_student,
                                 calibrate_loss_scales)


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset', type=str, default='IEMOCAPSix', choices=['IEMOCAPFour', 'IEMOCAPSix'])
    parser.add_argument('--audio-feature', type=str, default='wav2vec-large-c-UTT')
    parser.add_argument('--text-feature', type=str, default='deberta-large-4-UTT')
    parser.add_argument('--video-feature', type=str, default='manet_UTT')

    # ---- architecture: MUST match the teacher checkpoint (see train_student.py's docstring) ---- #
    parser.add_argument('--lstm_hidden_size', type=int, default=128)
    parser.add_argument('--graph-layers', type=int, default=1)
    parser.add_argument('--hg-layers', type=int, default=1)
    parser.add_argument('--n-graph-heads', type=int, default=4)
    parser.add_argument('--reliability-type', type=str, default='feature', choices=['scalar', 'feature'])
    parser.add_argument('--vue-reliability-type', type=str, default='feature', choices=['scalar', 'feature'])
    parser.add_argument('--d-e', type=int, default=None)

    # ---- architecture: free to differ from the teacher (no shape impact) ---- #
    parser.add_argument('--windowp', type=int, default=3)
    parser.add_argument('--windowf', type=int, default=3)

    # ---- student-only: missing-modality handling ---- #
    parser.add_argument('--prompt-type', type=str, default='none', choices=['none', 'constant', 'prototype'])
    parser.add_argument('--n-proto', type=int, default=10)
    parser.add_argument('--prompt-dim', type=int, default=None)
    parser.add_argument('--mask-type', type=str, default='constant-0.1',
                        help='Missing-rate for the student, as constant-<rate>.')

    # ---- distillation: CE is fixed at weight 1; prob/proto/rel are tunable ---- #
    parser.add_argument('--kd-temperature', type=float, default=2.0)
    parser.add_argument('--ot-epsilon', type=float, default=0.1, help='Sinkhorn entropic regularization.')
    parser.add_argument('--ot-iters', type=int, default=50, help='Sinkhorn iterations.')
    parser.add_argument('--disable-ot', action='store_true', default=False,
                        help='Drop Sinkhorn OT from the prob cluster, leaving KL alone. '
                             'Default off, i.e. prob = KD + OT as every run so far. The two '
                             'share one --lambda-prob and cannot be weighted apart, so this '
                             'is the only way to switch OT off.')
    parser.add_argument('--lambda-prob', type=float, default=1.0,
                        help='Weight for the prob cluster (KD + OT). 0 disables it.')
    parser.add_argument('--lambda-proto', type=float, default=1.0,
                        help='Weight for the proto cluster (r vs class prototypes). 0 disables it.')
    parser.add_argument('--lambda-rel', type=float, default=1.0,
                        help="Weight for the relation loss L_rel (modality nodes vs the consensus node). 0 disables it.")

    # ---- training (free to differ from the teacher) ---- #
    parser.add_argument('--no-cuda', action='store_true', default=False)
    parser.add_argument('--lr', type=float, default=0.0002)
    parser.add_argument('--l2', type=float, default=0.00001)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=100, help='Upper bound -- early stopping tracks session-out F1.')
    parser.add_argument('--inner-val', action='store_true', default=False,
                        help="Carve --inner-val-frac of each fold's TRAIN dialogues out as a "
                             'validation split and pick the checkpoint on it, then report the '
                             'held-out session at that checkpoint. Off by default, which keeps '
                             'the standard LOSO protocol where selection tracks the held-out '
                             'session itself.')
    parser.add_argument('--inner-val-frac', type=float, default=0.1,
                        help='Fraction of train dialogues used as inner validation. '
                             'Only read when --inner-val is set.')
    parser.add_argument('--early-stop-patience', type=int, default=20)
    parser.add_argument('--early-stop-delta', type=float, default=0.001)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=50)
    parser.add_argument('--loss-norm', type=str, default='none', choices=['none', 'calibrated'],
                        help="'calibrated' rescales proto/rel to CE's scale once per run, so their "
                             'lambdas are meaningful in [0, 1] (see train_student.calibrate_loss_scales).')
    parser.add_argument('--class-weight', type=str, default='none',
                        choices=['none', 'inverse', 'inverse-sqrt'],
                        help='Re-weight CE by inverse class frequency of the TRAIN split '
                             '(see utils.compute_class_weights). Default none = unchanged.')
    parser.add_argument('--optimizer', type=str, default='adamw', choices=['adam', 'adamw'],
                        help='See utils.make_optimizer. adamw with lr=2e-4 / l2=1e-5 is the '
                             'IEMOCAP default; the student reuses the teacher-side values.')

    args = parser.parse_args()
    mask_rate = float(args.mask_type.split('-')[-1])

    cuda = torch.cuda.is_available() and not args.no_cuda
    set_seed(args.seed, cuda)
    args.device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    save_log = os.path.join(path.LOG_DIR, 'student_iemocap', f'{args.dataset}')
    if not os.path.exists(save_log): os.makedirs(save_log)
    time_now = f"{datetime.datetime.now().strftime('%Y-%m-%d_%H_%M_%S')}"
    sys.stdout = Logger(filename=f"{save_log}/{time_now}_student_iemocap_{args.dataset}.txt", stream=sys.stdout)

    args.num_folder, args.n_classes, args.n_speakers = (
        (5, 4, 2) if args.dataset == 'IEMOCAPFour' else (5, 6, 2)
    )

    print(args)

    print('\n========== Reading Data ==========\n')
    audio_root = os.path.join(path.PATH_TO_FEATURES_Win[args.dataset], args.audio_feature)
    text_root = os.path.join(path.PATH_TO_FEATURES_Win[args.dataset], args.text_feature)
    video_root = os.path.join(path.PATH_TO_FEATURES_Win[args.dataset], args.video_feature)
    train_loaders, val_loaders, test_loaders, adim, tdim, vdim = get_loaders(
        audio_root=audio_root, text_root=text_root, video_root=video_root,
        num_folder=args.num_folder, batch_size=args.batch_size, dataset=args.dataset, num_workers=0,
        val_frac=args.inner_val_frac if args.inner_val else 0.0, val_seed=args.seed
    )
    sel_note = ('inner-val F1 (%.0f%% of train)' % (100 * args.inner_val_frac)
                if args.inner_val else 'session-out F1')

    print(f'\n========== Training Student, IEMOCAP 5-fold leave-one-session-out CV '
          f'(best checkpoint = best {sel_note}, mask_rate={mask_rate}, prompt_type={args.prompt_type}, '
          f'lambda_prob={args.lambda_prob}, lambda_proto={args.lambda_proto}, lambda_rel={args.lambda_rel} '
          f'(CE fixed=1), per fold) ==========\n')

    fold_f1, fold_acc = [], []

    for ii in range(args.num_folder):
        print(f'>>>>> Student fold {ii+1}/{args.num_folder} >>>>>')
        sessionout_loader = test_loaders[ii]
        start_time = time.time()

        teacher_args = copy.deepcopy(args)
        teacher_args.prompt_type = 'none'
        teacher = build_model(teacher_args, adim, tdim, vdim)
        teacher_state = load_teacher_checkpoint(args.dataset, fold_index=ii, map_location=args.device)
        teacher.load_state_dict(teacher_state)
        if cuda:
            teacher.cuda()
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher.eval()

        proto_t = compute_teacher_prototypes(args, teacher, train_loaders[ii], adim, tdim, vdim)
        ot_cost = compute_ot_cost_matrix(proto_t)
        print(f'  teacher prototypes computed: shape={tuple(proto_t.shape)}, '
              f'ot_cost shape={tuple(ot_cost.shape)}')

        student = build_model(args, adim, tdim, vdim)
        if cuda:
            student.cuda()

        cls_weight = None
        if args.class_weight != 'none':
            cls_weight = compute_class_weights(train_loaders[ii], args.n_classes, args.class_weight)
            print(f'  class weights ({args.class_weight}): {[round(float(x), 3) for x in cls_weight]}')
        cls_loss = MaskedCELoss(cls_weight)
        kl_loss = MaskedKLLoss(temperature=args.kd_temperature)
        proto_loss = PrototypeRelationLoss()
        ot_loss = None if args.disable_ot else SinkhornOTLoss(
            epsilon=args.ot_epsilon, n_iters=args.ot_iters)
        node_rel_loss = NodeRelationLoss()
        if cuda:
            cls_loss.cuda()


        args.proto_scale, args.rel_scale = 1.0, 1.0
        if args.loss_norm == 'calibrated':
            args.proto_scale, args.rel_scale = calibrate_loss_scales(
                args, teacher, student, cls_loss, kl_loss, proto_loss, proto_t,
                ot_loss, ot_cost, node_rel_loss, train_loaders[ii], mask_rate=mask_rate)
            print(f'  loss-norm calibrated: proto x{args.proto_scale:.0f}, rel x{args.rel_scale:.0f}')

        optimizer = make_optimizer(student.parameters(), args)

        # Default: selection tracks the held-out session itself (named
        # sessionout_*, not val_*, to keep that honest), since LOSO leaves no
        # validation session. --inner-val selects on a slice of this fold's
        # train dialogues instead and scores the session once at the end.
        sel_loader = val_loaders[ii] if args.inner_val else sessionout_loader
        sel_tag = 'inner_val' if args.inner_val else 'sessionout'
        sel_name = 'inner-val' if args.inner_val else 'session-out'

        best_sel_fscore = 0.0
        best_sel_acc = 0.0
        best_model_state = None
        epochs_no_improve = 0

        for epoch in range(args.epochs):
            (train_acc, train_fscore, train_loss, train_ce, train_kd, train_proto, train_ot, train_node_rel) = train_or_eval_student(
                args, teacher, student, cls_loss, kl_loss, proto_loss, proto_t,
                ot_loss, ot_cost, node_rel_loss,
                train_loaders[ii], mask_rate=mask_rate, optimizer=optimizer, train=True)
            (sel_acc, sel_fscore, sel_loss, so_ce, so_kd, so_proto, so_ot, so_node_rel) = train_or_eval_student(
                args, teacher, student, cls_loss, kl_loss, proto_loss, proto_t,
                ot_loss, ot_cost, node_rel_loss,
                sel_loader, mask_rate=mask_rate, optimizer=None, train=False)

            print(f'epoch:{epoch+1}; train_fscore:{train_fscore:2.2%}; train_acc:{train_acc:2.2%}; '
                  f'train_loss:{train_loss} (ce={train_ce}, kd={train_kd}, proto={train_proto}, ot={train_ot}, '
                  f'node_rel={train_node_rel}); '
                  f'{sel_tag}_fscore:{sel_fscore:2.2%}; {sel_tag}_acc:{sel_acc:2.2%}; '
                  f'{sel_tag}_loss:{sel_loss} (ce={so_ce}, kd={so_kd}, proto={so_proto}, ot={so_ot}, '
                  f'node_rel={so_node_rel})')

            if sel_fscore > best_sel_fscore + args.early_stop_delta:
                best_sel_fscore = sel_fscore
                best_sel_acc = sel_acc
                epochs_no_improve = 0
                best_model_state = copy.deepcopy(student.state_dict())
                print(f"  New best student {sel_name} F1: {best_sel_fscore:.4f}.")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= args.early_stop_patience:
                    print(f"  Early stopping student after {epoch + 1} epochs.")
                    break

        report_f1, report_acc = best_sel_fscore, best_sel_acc
        if args.inner_val and best_model_state is not None:
            student.load_state_dict(best_model_state)
            report_acc, report_f1 = train_or_eval_student(
                args, teacher, student, cls_loss, kl_loss, proto_loss, proto_t,
                ot_loss, ot_cost, node_rel_loss,
                sessionout_loader, mask_rate=mask_rate, optimizer=None, train=False)[:2]

        if args.inner_val:
            print(f'>>>>> Student fold {ii+1}: best_inner_val_f1={best_sel_fscore:.4f}, '
                  f'sessionout_f1={report_f1:.4f}, sessionout_acc={report_acc:.4f}, '
                  f'duration={time.time()-start_time:.2f}s >>>>>')
        else:
            print(f'>>>>> Student fold {ii+1}: best_sessionout_f1={best_sel_fscore:.4f}, '
                  f'best_sessionout_acc={best_sel_acc:.4f}, '
                  f'duration={time.time()-start_time:.2f}s >>>>>')

        fold_f1.append(report_f1)
        fold_acc.append(report_acc)

        save_student_checkpoint(best_model_state, args.dataset, fold_index=ii)

    print(f'\n====== Student summary (5-fold leave-one-session-out CV, '
          f'selected on {sel_note}): '
          f'mean session-out F1={np.mean(fold_f1):.4f}, mean session-out acc={np.mean(fold_acc):.4f} ======')
