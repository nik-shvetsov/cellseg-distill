# Collection of notebooks to train, distill and eval models for cell segmentation and classification

## Content

1. nb_train

    1) Train resnet50 based model on PanNuke dataset (cellseg_train_resnet_pannuke.ipynb)
    2) Train H-optimus-0 based model on PanNuke dataset (cellseg_train_hopt_pannuke.ipynb)
    3) Train H-optimus-0 based model on combined dataset (PanNuke + MoNuSAC) (cellseg_train_hopt_pannuke_monusac.ipynb)

2. nb_distill

    1) Train mobileViTv2 model using teacher model based on H-optimus-0 and combined dataset (PanNuke + MoNuSAC) (cellseg_distill_hopt_mobilevit.ipynb)

3. nb_eval
    1) Evaluate trained H-optimus-0 based model on PanNuke dataset (cellseg_inference_val_step2_hopt.ipynb)
    2) Evaluate trained resnet50 based model on PanNuke dataset (cellseg_inference_val_step2_resnet.ipynb)
    3) Evaluate teacher model on combined dataset (cellseg_inference_val_step3_teacher_hopt.ipynb)
    4) Evaluate tstudent model on combined dataset (cellseg_inference_val_step3_student_mobilevit.ipynb)
    
This project is licensed under the MIT License - see the LICENSE file for details.

The project contains code from the original cell segmentation and 3rd-party libraries that have permissive licenses:

- Cellpose [https://github.com/MouseLand/cellpose] (BSD-3)
- timm [https://github.com/huggingface/pytorch-image-models] (Apache-2)
- cellseg_models.pytorch [https://github.com/okunator/cellseg_models.pytorch] (MIT)
- hover_net [https://github.com/vqdang/hover_net] (MIT)
