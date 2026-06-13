# Synthetic-augmentation fine-tune: real LUMPI + UrbanTwin synthetic frames.
#
# The direct counterpart to the CBGS experiment, changing only the DATA.
# CBGS resampled the ~34 real motorcycles and did not help. This instead
# concatenates the real LUMPI training set with a subset of UrbanTwin
# synthetic frames (260k diverse synthetic motorcycles), testing whether
# *more diverse* rare-class data succeeds where resampling failed. Same
# init (continue from the real fine-tune epoch_20), same schedule, same
# gradient clipping, so any difference is attributable to the synthetic
# data. Scored by eval_lumpi_detection.py on the REAL LUMPI val
# (sim-to-real for the rare class).

_base_ = ['/mnt/T9/parham/lidar-pilot/mmdetection3d/configs/centerpoint/'
          'centerpoint_pillar02_second_secfpn_head-circlenms_8xb4-cyclic-20e_nus-3d.py']

custom_imports = dict(
    imports=['lidar_pilot.mmdet3d_plugins.lumpi_dataset'],
    allow_failed_imports=False)

class_names = ['car', 'truck', 'bus', 'pedestrian', 'bicycle',
               'motorcycle', 'scooter']
real_root = '/mnt/T9/parham/lidar-pilot/data/lumpi/m5_kit/'
synth_root = '/mnt/T9/parham/lidar-pilot/data/urbantwin/lumpi_kit/'
point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]

model = dict(
    pts_bbox_head=dict(
        tasks=[dict(num_class=7, class_names=class_names)]))

train_pipeline = [
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=5, use_dim=5),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
    dict(type='GlobalRotScaleTrans',
         rot_range=[-0.3925, 0.3925],
         scale_ratio_range=[0.95, 1.05],
         translation_std=[0.2, 0.2, 0.2]),
    dict(type='RandomFlip3D',
         flip_ratio_bev_horizontal=0.5,
         flip_ratio_bev_vertical=0.5),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='PointShuffle'),
    dict(type='Pack3DDetInputs',
         keys=['points', 'gt_bboxes_3d', 'gt_labels_3d']),
]

test_pipeline = [
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=5, use_dim=5),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='Pack3DDetInputs', keys=['points']),
]


def _ds(root, ann):
    return dict(type='LumpiDataset', data_root=root, ann_file=ann,
                data_prefix=dict(pts='bins'), pipeline=train_pipeline,
                metainfo=dict(classes=class_names),
                modality=dict(use_lidar=True, use_camera=False),
                box_type_3d='LiDAR', test_mode=False)


train_dataloader = dict(
    _delete_=True,
    batch_size=8,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='ConcatDataset',
        # real and synthetic infos record different z_shift values (the bins
        # are already shifted; it is only a record), so ignore it when the
        # wrapper checks that the two datasets' metainfo agree
        ignore_keys=['z_shift'],
        datasets=[_ds(real_root, 'lumpi_infos_train.pkl'),
                  _ds(synth_root, 'urbantwin_infos_train.pkl')]))

val_dataloader = None
val_cfg = None
val_evaluator = None

test_dataloader = dict(
    _delete_=True,
    batch_size=1,
    num_workers=2,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='LumpiDataset',
        data_root=real_root,
        ann_file='lumpi_infos_val.pkl',
        data_prefix=dict(pts='bins'),
        pipeline=test_pipeline,
        metainfo=dict(classes=class_names),
        modality=dict(use_lidar=True, use_camera=False),
        box_type_3d='LiDAR',
        test_mode=True))
test_cfg = dict()
test_evaluator = dict(type='DumpResults',
                      out_file_path='/mnt/T9/parham/lidar-pilot/work_dirs/'
                                    'lumpi_synth_finetune/test_results.pkl')

train_cfg = dict(_delete_=True, type='EpochBasedTrainLoop', max_epochs=4)

param_scheduler = [dict(type='ConstantLR', factor=1.0, begin=0, end=4,
                        by_epoch=True)]
optim_wrapper = dict(optimizer=dict(lr=1e-4),
                     clip_grad=dict(max_norm=10, norm_type=2))

load_from = '/mnt/T9/parham/lidar-pilot/work_dirs/lumpi_finetune/epoch_20.pth'

default_hooks = dict(checkpoint=dict(interval=5))
