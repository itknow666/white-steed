# V15 双卡自动训练队列看板

- 最后更新：2026-12-02 18:58:55
- 当前保底冠军：`submission/v14-dualview-champion-20261202`（Val Acc `75.54%`, Macro-F1 `73.03%`, L4 `55.11 ms`, S_proj `97.3027`）
- 阶段 0 决策：`hand_roi_mode=yolo11n_pose`, `pose_wrist_recall=0.9595`, `x3d_oof_gate=True`, `pose_oof_gate=False`, `promoted=v15_s2_anchor_3eq`

| ID | 阶段 | 算力 | 状态 | 任务说明 | 关键指标 | 备注 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `L0_pose_x3d_probe` | Phase 0 | Local-5070Ti | **done** | YOLO11n-pose IR hand recall + X3D-M load + V14 OOF noise weights | wrist_recall=0.9595, hand_roi_mode=yolo11n_pose, x3d_32f_ms=17.04, noise_dw=9 | Gate >= 80% wrist recall -> yolo11n_pose else ir_motion_centroid |
| `C0_colab_smoke` | Phase 0 | Colab-L4 | **done** | Unpack Drive tars + V-JEPA 2 ViT-L & VideoMAE-L smoke test | gpu=L4-24GB, vjepa2=ok | Auto-fallback to VideoMAE-Large-K710 if V-JEPA2 fails |
| `L1_build_caches` | Phase 1 | Local-5070Ti | **done** | Build 32f-192-IRC + 16f-224-Hand-IRC + optional Pose-16f caches | hand_roi_mode=yolo11n_pose | Uses Phase 0 hand_roi_mode decision |
| `L2_x3d_32f_oof` | Phase 1 | Local-5070Ti | **done** | 32f X3D-M (3.8M) 4-fold OOF + Full + OOF complementarity check | x3d_oof_f1=59.75, v14_oof_f1=65.79, blend_oof_f1=66.43 | Z-Score KD from super_oof_v14 + noise weights |
| `L3_pose_head_oof` | Phase 1 | Local-5070Ti | **done** | 2.0M PoseKinematicsNet 4-fold OOF + Full (if wrist recall >= 80%) | pose_oof_f1=35.19, blend_oof_f1=65.84 | Skipped automatically if hand_roi_mode != yolo11n_pose |
| `C1_vjepa2_vitl_oof` | Phase 1 | Colab-L4 | **done** | Offline Giant Teacher 1: V-JEPA2 ViT-L-SSv2 (300M) 4-fold OOF | fold0_acc=75.0, fold0_f1=68.86, oof_acc=71.73, oof_f1=65.78 | Training-only distillation teacher; zero inference params |
| `C2_vmae_large_ssv2_oof` | Phase 1 | Colab-L4 | **skipped** | Offline Giant Teacher 2: VideoMAE-Large-SSv2 (304M) 4-fold OOF | - | HF repo unavailable; skipped cleanly |
| `C3_merge_super_v15` | Phase 1 | Colab-L4 | **done** | Merge Super-Teacher V15 OOF + noise_weights_v15.json -> Drive | oof_acc=74.84, oof_f1=69.83, weights=[0.6595, 0.3405] | Weights fit strictly on 1995 train OOF (zero val leakage) |
| `L4_ssv2_vitb_v14kd` | Phase 2 | Local-5070Ti | **failed** | SSv2-ViT-B (86.5M) Dual-View 16f Z-Score KD (from V14 OOF) | - | Fixed transformers-free loader + exact 1.4x cache |
| `L4b_hand_roi_vitb_v14kd` | Phase 2 | Local-5070Ti | **done** | K710 Dual-View ViT-B (1.4x Full + 95.95% Pose Hand-ROI, Z-Score KD) | best_epoch=13, best_val_acc=75.5365, best_val_score=146.9885, swa_val_acc=75.5365, swa_val_f1=71.5025, elapsed_sec=3569.2 | Runs while Colab trains Phase 1; feeds Agentic Hand Zoom |
| `L4c_focus_queries_v14kd` | Phase 2 | Local-5070Ti | **done** | K710 Dual-View ViT-B + FocusQueries (q=4, Z-Score KD) | best_epoch=14, best_val_acc=75.5365, best_val_score=146.422, swa_val_acc=75.5365, swa_val_f1=71.2854, elapsed_sec=3590.5 | FocusVideo-inspired local action queries ablation |
| `C4_v15_k710_soup` | Phase 2 | Colab-L4 | **running** | 3-seed V15 Dual-View ViT-B (K710 + Super-V15 + Z-Score KD) -> Uniform Soup | - | Seeds 42/101/202, class_power 0.45/0.50/0.55, 0.85-1.0 scale jitter |
| `C5_v15_k710_hand_roi` | Phase 2 | Colab-L4 | **pending** | V15 Dual-View ViT-B (Full + Hand-ROI view, Super-V15 + Z-Score KD) | - | Specialist for fine hand micro-actions & Agentic Zoom |
| `C6_v15_ssv2_student` | Phase 2 | Colab-L4 | **pending** | V15 Dual-View SSv2-ViT-B (Super-V15 + Z-Score KD + FocusQueries) | - | SSv2 initialization + FocusVideo-inspired local queries |
| `L5_v15_local_retrain` | Phase 2 | Local-5070Ti | **done** | Pull Super-V15 from Drive -> Re-distill 32f X3D-M + Pose/Hand ablation | - | Polls Drive for super_oof_v15.npz & Colab soups |
| `L6_agent_routing_eval` | Phase 3 | Local-5070Ti | **done** | Evaluate Single-Pass V15 vs 3 Agentic Routing architectures (A1/A2/A3) | best=v15_s2_anchor_3eq, val_acc=75.9657, val_f1=73.864, promoted=True | Threshold tau fit strictly on OOF; L4 est <= 80ms |
| `L7_package_and_verify` | Phase 3 | Local-5070Ti | **done** | Promotion Gate + Package submission/v15-candidate + Offline/466-Val check | val_acc=75.9657, val_f1=73.864 | Only promotes if OOF+Val beat 75.54%/73.03% by >= +0.4% and L4 <= 80ms |
