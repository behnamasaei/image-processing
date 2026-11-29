dataset_ocr:
دایرکتوری train مخصوص ocr paddle
pass_ocr.ipynb
شروع به نمایش فیلد ها میکند و باید مقادیر را وارد کنیم


===========================================================

train_ocr.ipynb
سلول اول از دیتا های وارد شده train , val برای دیتاست جهت اموزش paddle می سازد

===========================================================
https://claude.ai/chat/118269a1-3715-47de-9046-ba1afb3809f0


در دایرکتور Repository/paddleOcr که از git کلون کردیم
فایل
my_rec.yml:

Global:
  debug: false
  use_gpu: false
  epoch_num: 50
  log_smooth_window: 20
  print_batch_step: 10
  save_model_dir: ./output/rec_fa
  save_epoch_step: 3
  eval_batch_step: [0, 200]
  cal_metric_during_train: true
  pretrained_model: ./pretrain/arabic_PP-OCRv3_rec_train/best_accuracy
  checkpoints:
  save_inference_dir:
  use_visualdl: false
  infer_img: ./doc/imgs_words/arabic/ar_2.jpg
  character_dict_path: /home/behnam/Repositories/image-processing/dataset_ocr/paddle_dataset/dict.txt
  max_text_length: 40
  infer_mode: false
  use_space_char: true
  distributed: true
  save_res_path: ./output/rec/predicts_ppocrv3_arabic.txt


Optimizer:
  name: Adam
  beta1: 0.9
  beta2: 0.999
  lr:
    name: Cosine
    learning_rate: 0.0005
    warmup_epoch: 5
  regularizer:
    name: L2
    factor: 3.0e-05


Architecture:
  model_type: rec
  algorithm: SVTR_LCNet
  Transform:
  Backbone:
    name: MobileNetV1Enhance
    scale: 0.5
    last_conv_stride: [1, 2]
    last_pool_type: avg
    last_pool_kernel_size: [2, 2]
  Head:
    name: MultiHead
    head_list:
      - CTCHead:
          Neck:
            name: svtr
            dims: 64
            depth: 2
            hidden_dims: 120
            use_guide: True
          Head:
            fc_decay: 0.00001
      - SARHead:
          enc_dim: 512
          max_text_length: *max_text_length

Loss:
  name: MultiLoss
  loss_config_list:
    - CTCLoss:
    - SARLoss:

PostProcess:
  name: CTCLabelDecode

Metric:
  name: RecMetric
  main_indicator: acc
  ignore_space: False

Train:
  dataset:
    name: SimpleDataSet
    data_dir: /home/behnam/Repositories/image-processing/dataset_ocr/paddle_dataset/
    ext_op_transform_idx: 1
    label_file_list:
    - /home/behnam/Repositories/image-processing/dataset_ocr/paddle_dataset/train.txt
    transforms:
    - DecodeImage:
        img_mode: BGR
        channel_first: false
    - RecConAug:
        prob: 0.5
        ext_data_num: 2
        image_shape: [48, 320, 3]
    - RecAug:
    - MultiLabelEncode:
    - RecResizeImg:
        image_shape: [3, 48, 320]
    - KeepKeys:
        keep_keys:
        - image
        - label_ctc
        - label_sar
        - length
        - valid_ratio
  loader:
    shuffle: true
    batch_size_per_card: 16
    drop_last: true
    num_workers: 4
Eval:
  dataset:
    name: SimpleDataSet
    data_dir: /home/behnam/Repositories/image-processing/dataset_ocr/paddle_dataset/
    label_file_list:
    - /home/behnam/Repositories/image-processing/dataset_ocr/paddle_dataset/val.txt
    transforms:
    - DecodeImage:
        img_mode: BGR
        channel_first: false
    - MultiLabelEncode:
    - RecResizeImg:
        image_shape: [3, 48, 320]
    - KeepKeys:
        keep_keys:
        - image
        - label_ctc
        - label_sar
        - length
        - valid_ratio
  loader:
    shuffle: false
    drop_last: false
    batch_size_per_card: 16
    num_workers: 2








شروع فرآیند آموزش با دستور زیر

source ~/paddle_env/bin/activate

sed -i 's/epoch_num: 50/epoch_num: 3/' configs/rec/my_rec.yml
nohup python tools/train.py -c configs/rec/my_rec.yml > train.log 2>&1 &
tail -f train.log

===========================================================