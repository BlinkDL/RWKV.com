const allProjects = [
  {
    "title": "Crop Leaf Lesion Phenotyping with a Linear-Complexity RWKV Network: Accuracy Limits and Applicability",
    "description": "This study evaluates a 15.7M-parameter linear-key RWKV-UNet variant for crop leaf lesion segmentation under a three-seed protocol. Switching to fp32 raised soft-Dice from 0.400 to 0.487 while cutting cross-seed standard deviation from 0.049 to 0.021, and the model completed whole-image 2048×2048 passes where two baselines ran out of memory.",
    "date": "2026-12-11",
    "tags": "Image",
    "img": "images/papers-images/img-20261211-1.jpg",
    "link": "https://www.mdpi.com/2223-7747/15/24/3932"
  },
  {
    "title": "FEGF-Net: A Fuzzy-Aware Edge–Global Fusion Network for Skin Lesion Segmentation Using Differentiable Mamdani Inference and Hybrid PSO–ASO",
    "description": "FEGF-Net pairs a ConvNeXt-Base encoder with a three-iteration RWKV-EGF edge–global fusion block using four-way shift and linear-complexity RWKV attention, followed by differentiable Mamdani fuzzy inference. Under five-fold cross-validation, it achieved Dice scores of 93.19% on ISIC 2016, 91.93% on ISIC 2017, and 93.17% on HAM10000.",
    "date": "2026-12-10",
    "tags": "Image",
    "img": "images/papers-images/img-20261210-1.jpg",
    "link": "https://www.mdpi.com/2076-3417/16/24/12262"
  },
  {
    "title": "Lightweight low-light image enhancement via RWKV and texture-structure decoupling",
    "description": "TSLR decouples low-light images into structural skeletons and fine textures via semi-sparse filtering and embeds RWKV blocks for global modeling. With only 47k parameters and 1.30G FLOPs, it reaches 25.71 dB, 28.24 dB, and 26.89 dB PSNR on LOL-v1, LOL-v2 real, and LOL-v2 synthetic.",
    "date": "2026-12-09",
    "tags": "Image",
    "img": "images/papers-images/img-20261209-1.jpg",
    "link": "https://iopscience.iop.org/article/10.1088/1361-6501/aec6be"
  },
  {
    "title": "Optimized transformer-LPI and hybrid RWKV-GRU neural networks for solar PV power imputation and forecasting",
    "description": "To handle missing historical records in solar photovoltaic forecasting, this framework combines a Transformer-LPI imputation network with a hybrid RWKV-GRU forecasting model optimized by the hummingbird algorithm. At a 90% missing rate under MCARP, the hybrid RWKV-GRU network achieved an RMSE of 1.24, MAPE of 6.46, and MAE of 6.33.",
    "date": "2026-12-07",
    "tags": "Sequence",
    "img": "images/papers-images/img-20261207-1.jpg",
    "link": "https://www.sciencedirect.com/science/article/pii/S2949821X26007246"
  },
  {
    "title": "TopoRWKV: Topology-aware RWKV for 3D point cloud learning via geometry-informed local interaction",
    "description": "TopoRWKV builds a 3D point cloud encoder on RWKV-7 using parameter-free Soft-TMS and Geometry-Calibrated Local Aggregation (GCLA) alongside Hilbert serialization. On ScanObjectNN PB_T50_RS, it improves accuracy by 2.85 percentage points over the RWKV baseline while GCLA cuts local-branch FLOPs by 87.5% and added latency by 38.0% versus edge-wise MLPs.",
    "date": "2026-12-03",
    "tags": "3D/4D",
    "img": "images/papers-images/img-20261203-1.jpg",
    "link": "https://doi.org/10.1016/j.neucom.2026.135884"
  },
  {
    "title": "DRS-RWKV: Degradation-Residual Guided Sparse RWKV Proximal Unfolding Module for Pansharpening",
    "description": "DRS-RWKV decomposes high-resolution multispectral images into an upsampled spectral base and sparse residual code, back-projecting LRMS and PAN degradation residuals across three unfolding stages to modulate an RWKV mixer with PAN edge priors. On reduced-resolution WorldView-2, it reaches 42.15 dB PSNR (+0.45 dB over Pan-Mamba, +0.13 dB over RWKVFusion) and lowers ERGAS to 0.96.",
    "date": "2026-12-02",
    "tags": "Image",
    "img": "images/papers-images/img-20261202-1.jpg",
    "link": "https://ieeexplore.ieee.org/document/11821374/"
  },
  {
    "title": "GAC-R: An Infrared Small Target Detection Model Based on Gaussian Annular Convolution Coupled with the RWKV Architecture",
    "description": "GAC-R pairs a PSF-inspired Gaussian Annular Convolution (GAC) with an Aggregated-Shift A-RWKV block to capture global context at linear complexity for infrared small target detection. It achieves the highest IoU and detection probability on NUAA-SIRST and IRSTD-1k while reaching 46.56 FPS on UAVB.",
    "date": "2026-12-01",
    "tags": "Image",
    "img": "images/papers-images/img-20261201-1.jpg",
    "link": "https://ieeexplore.ieee.org/document/11791829/"
  },
  {
    "title": "When Less Memory Helps: Selective Recall and Compression Pressure in Recurrent Models",
    "description": "Fine-tuning raised RWKV-7’s recall accuracy from 8% to 97% when a full name identified the target among 256 biographies. In synthetic recall tests, models with smaller recurrent states relied on cues even for shorter lists.",
    "date": "2026-11-30",
    "tags": "Language",
    "img": "images/papers-images/img-20261130-1.jpg",
    "link": "https://arxiv.org/abs/2611.40596"
  },
  {
    "title": "MT-RWKV: A Lightweight VRWKV-Based Multi-Task Framework for Breast Ultrasound Lesion Localization and Image-Level Diagnosis",
    "description": "MT-RWKV uses a shared Vision RWKV backbone to segment breast lesions in ultrasound images and assign each image to one of three diagnostic classes. Five-fold validation yielded segmentation Dice scores of 83.09% on BUSI and 94.53% on BUS-UCLM.",
    "date": "2026-11-26",
    "tags": "Image",
    "img": "images/papers-images/img-20261126-1.jpg",
    "link": "https://www.mdpi.com/2075-4418/16/23/4000"
  },
  {
    "title": "RWKV-Med: A Lightweight Hybrid RWKV-Hyena Network with Axial Decoder Refinement for Skin Lesion Segmentation",
    "description": "RWKV-Med places quad-directional shift and bidirectional WKV blocks in high-resolution early stages and HyenaPixel blocks in late stages, refined by an all-MLP axial decoder. With 0.69M parameters and 0.55 GFLOPs, it reaches 90.35%, 84.60%, and 84.95% mIoU on ISIC 2016–2018, with RWKV stages adding 0.97 mIoU in ablation.",
    "date": "2026-11-25",
    "tags": "Image",
    "img": "images/papers-images/img-20261125-1.jpg",
    "link": "https://www.researchsquare.com/article/rs-11647761/v1"
  },
  {
    "title": "RWKV-MIL: Efficient Weakly Supervised Histopathology Image Segmentation via Hilbert Curve-Based Linear Attention",
    "description": "RWKV-MIL uses bidirectional WKV to aggregate pixel features for weakly supervised histopathology segmentation. With the number of scans held constant, replacing horizontal scans with Hilbert-curve scans improved F1 on positive images across three datasets.",
    "date": "2026-11-24",
    "tags": "Image",
    "img": "images/papers-images/img-20261124-1.jpg",
    "link": "https://www.mdpi.com/2075-4418/16/23/3950"
  },
  {
    "title": "PestWeave: Linking Semantic Modeling and Evidence-Guided Text Modulation through Visual Prototypes for Fine-Grained Pest Learning",
    "description": "PestWeave uses visual prototypes to order its scans and semantic WKV to refine features for fine-grained pest recognition. On QianFSD, removing semantic WKV while retaining the prototypes and spatial scans reduced accuracy by 6.87 percentage points.",
    "date": "2026-11-23",
    "tags": "Image",
    "img": "images/papers-images/img-20261123-1.jpg",
    "link": "https://arxiv.org/html/2611.30796v1"
  },
  {
    "title": "RWKV-RTM: RWKV-inspired region-state temporal modeling for robust visual object tracking",
    "description": "RWKV-RTM maintains separate recurrent states for an object and its background to track the object across video frames. Training the new temporal module with each of five existing trackers frozen improved tracking accuracy for all five.",
    "date": "2026-11-17",
    "tags": "3D/4D",
    "img": "images/papers-images/img-20261117-1.jpg",
    "link": "https://doi.org/10.1016/j.patcog.2026.115339"
  },
  {
    "title": "Elliptic-WKV: learned edge-stopping propagation for hyperspectral image classification",
    "description": "Elliptic-WKV extends bidirectional WKV propagation from a path to a learned two-dimensional grid. The authors evaluate how well it limits mixing across class boundaries and classifies hyperspectral pixels on three benchmarks.",
    "date": "2026-11-16",
    "tags": "Image",
    "img": "images/papers-images/img-20261116-1.jpg",
    "link": "https://link.springer.com/article/10.1007/s10044-026-01813-w"
  },
  {
    "title": "DMBG-RWKV: Adjacent Depth Mixing and Boundary-Guided Feature Harmonization for Medical Image Segmentation",
    "description": "DMBG-RWKV combines RWKV linear attention with information from adjacent medical image slices. Boundary features guide the decoder during segmentation. The model achieved mean Dice scores of 92.38% on ACDC and 73.27% on RRM.",
    "date": "2026-11-14",
    "tags": "Image",
    "img": "images/papers-images/img-20261114-1.jpg",
    "link": "https://link.springer.com/chapter/10.1007/978-981-92-7204-4_15"
  },
  {
    "title": "MusicRWKV: A Multimodal RWKV Framework for Music Representation Learning",
    "description": "MusicRWKV learns from audio waveforms, spectra, and music metadata together. In two pretraining runs with the same data and optimization settings, adding Soft ROSA raised validation accuracy from 93.30% to 94.82%.",
    "date": "2026-11-12",
    "tags": "Audio",
    "img": "images/papers-images/img-20261112-1.jpg",
    "link": "https://arxiv.org/abs/2611.16718"
  },
  {
    "title": "CPCLNet: Advancing Cross-Modal Few-Shot Medical Image Segmentation with Clustering-Inspired Prototype Consistency Learning",
    "description": "CPCLNet uses RWKV to propagate affinities between class prototypes and image locations for few-shot medical image segmentation. The experiments test transfer from CT to MRI and from CT to PET.",
    "date": "2026-11-12",
    "tags": "Image",
    "img": "images/papers-images/img-20261112-2.jpg",
    "link": "https://doi.org/10.1109/TMI.2026.3753036"
  },
  {
    "title": "DAPointRWKV: Domain Adaptive Vision RWKV for Point Cloud Completion",
    "description": "DAPointRWKV encodes incomplete point clouds with a geometry-aware RWKV backbone and progressively reconstructs the missing structure. The authors train on synthetic data and test transfer to real scans from ScanNet, Matterport3D, and KITTI.",
    "date": "2026-11-09",
    "tags": "3D/4D",
    "img": "images/papers-images/img-20261109-1.jpg",
    "link": "https://doi.org/10.1145/3767308.3834902"
  },
  {
    "title": "Neural Image Compression with Internal-External Prior Fusion and Alignment",
    "description": "A spatial and channel RWKV module combines priors from an individual image with a shared dictionary in a neural image codec. The authors report an average BD-rate reduction of 21.65% against VTM-22.0-Intra across seven benchmarks.",
    "date": "2026-11-05",
    "tags": "Image",
    "img": "images/papers-images/img-20261105-1.jpg",
    "link": "https://arxiv.org/abs/2611.07644"
  },
  {
    "title": "Advancing multi-task dense prediction with RWKV: A unified approach to perception and interaction",
    "description": "Window-WKV lets pixel-level prediction tasks exchange features inside local windows of a multistage decoder. The authors evaluate joint dense prediction on PASCAL-Context and NYUDv2.",
    "date": "2026-11",
    "tags": "Image",
    "img": "images/papers-images/img-20261108-1.jpg",
    "link": "https://doi.org/10.1016/j.patcog.2026.115305"
  },
  {
    "title": "Adaptive memory-driven representation learning for heterogeneous multi-turbine remaining useful life prediction",
    "description": "AHP-RWKV models wind turbine operating histories with adaptive time decay and uses hierarchical prototypes to account for differences between turbines. The authors evaluate remaining useful life predictions for 36 turbines at three wind farms in the CARE dataset.",
    "date": "2026-11",
    "tags": "Sequence",
    "img": "images/papers-images/img-20261128-1.jpg",
    "link": "https://doi.org/10.1016/j.isci.2026.118386"
  },
  {
    "title": "RWKV-AGF: An Adaptive Guided-Filter Attention Network for Retinal Vessel Segmentation",
    "description": "The authors compare RWKV attention variants in three retinal vessel segmentation backbones on CHASE_DB1 and HRF. Pairing FSGNet with RWKV-Hybrid yielded an F1 score of 0.8369 on HRF.",
    "date": "2026-10-26",
    "tags": "Image",
    "img": "images/papers-images/img-20261026-1.jpg",
    "link": "https://doi.org/10.1145/3841905.3841928"
  },
  {
    "title": "A progressive receptance weighted key value network for multimodal medical image fusion",
    "description": "PRFusion uses RWKV in both the encoder and the decoder to progressively align and fuse structural and functional information from different imaging modalities. The authors evaluate three medical image fusion tasks and release their implementation.",
    "date": "2026-10-22",
    "tags": "Image",
    "img": "images/papers-images/img-20261022-1.jpg",
    "link": "https://doi.org/10.1016/j.asoc.2026.116704"
  },
  {
    "title": "WheatNet: A lightweight network for wheat seedling detection and counting in complex fields",
    "description": "WheatNet introduces the WheatSC dataset and combines a GE-VRWKV backbone, rotation-enhanced area attention, and a WIoU-NWD loss for wheat seedling detection. The reported model has 3.83M parameters and runs at 156 FPS on the test platform, achieving 92.70% mAP@0.5 and 82.82% mAP@0.5:0.95, gains of 3.98 and 4.86 percentage points over the YOLO11 baseline.",
    "date": "2026-10-16",
    "tags": "Image",
    "img": "images/papers-images/img-20261016-1.jpg",
    "link": "https://doi.org/10.1016/j.atech.2026.102648"
  },
  {
    "title": "Frame-Wise Streaming for Efficient Learned Speech Compression",
    "description": "StreamLSC combines RNN-mode RWKV state propagation, boundary-cached causal convolutions, intra-frame layer normalization, and a streamable entropy quantizer for causal frame-level speech compression. The reported evaluations show average BD-rate savings of 51.37% by ViSQOL and 53.99% by PESQ, alongside improved subjective MUSHRA results.",
    "date": "2026-10-15",
    "tags": "Audio",
    "img": "images/papers-images/img-20261015-1.jpg",
    "link": "https://arxiv.org/abs/2610.21998"
  },
  {
    "title": "Multi-direction shift RWKV and frequency-aware semantic network with for Ultrasound Image Segmentation",
    "description": "MDS-RWKV combines multi-direction spatial shifts with linear-complexity WKV recurrence for ultrasound image segmentation. Spatial and Spectral Cross Aggregation fuses multi-scale spatial and Fourier-domain features, while a Global and Local Feature Decoder reconstructs masks. Reported mIoU scores are 71.27% on BUSI, 84.18% on BUS-BRA, and 79.87% on TN-SCUI.",
    "date": "2026-10-14",
    "tags": "Image",
    "img": "images/papers-images/img-20261014-1.jpg",
    "link": "https://doi.org/10.1088/2631-8695/aeb473"
  },
  {
    "title": "Wavelet-Enhanced Dual-Domain RWKV–Transformer Network for License Plate Recognition",
    "description": "Wavelets enhance features in license plate images before a hybrid RWKV–Transformer sequence module recognizes the characters. The authors evaluate the recognition system on the CCPD dataset.",
    "date": "2026-10-13",
    "tags": "Image",
    "img": "images/papers-images/img-20261013-1.jpg",
    "link": "https://ssrn.com/abstract=7607420"
  },
  {
    "title": "A State Monitoring Method for Shear Hinges in Floating Slab Tracks Based on FMTF and PCNN-RWKV Fusion Network",
    "description": "This shear-hinge monitoring method transforms floating-slab vibration spectra into Frequency Domain Markov Transition Field images, extracts multi-scale features with parallel convolutional networks, and fuses cross-channel dependencies with RWKV. On metro-line data, reported accuracies are 98.19% for normal states, 95.39% for abnormal responses, and 99.37% for fractures, with 97.62% overall accuracy.",
    "date": "2026-10-12",
    "tags": "Sequence",
    "img": "images/papers-images/img-20261012-1.jpg",
    "link": "https://doi.org/10.3390/s26206446"
  },
  {
    "title": "Compute-Optimal Scaling Laws for Spiking Language Models",
    "description": "This Chinchilla-style IsoFLOP study evaluates SpikeGPT-family language models with an RWKV backbone. Under total-parameter counting, the compute-optimal frontier scales as N_opt proportional to C^0.56. Comparisons with non-spiking RWKV and Transformer baselines separate a backbone loss cost of about 0.16 nats from a spiking cost that falls from 0.34 to 0.23 nats over the tested compute range.",
    "date": "2026-10-10",
    "tags": "Language",
    "img": "images/papers-images/img-20261010-2.jpg",
    "link": "https://arxiv.org/abs/2610.15146"
  },
  {
    "title": "TSFANet: Two-Stage Feature Aggregation Network for pavement crack segmentation",
    "description": "TSFANet combines parallel ResNet and RWKV backbones for local crack details and global structural dependencies. Its two-stage feature aggregation uses implicit-explicit interaction, semantic gating, spatial-frequency attention, and hierarchical refinement to recover thin and fragmented pavement cracks.",
    "date": "2026-10-10",
    "tags": "Image",
    "img": "images/papers-images/img-20261010-1.jpg",
    "link": "https://www.sciencedirect.com/science/article/abs/pii/S0950061826027716"
  },
  {
    "title": "HART: Hybrid Attention-RWKV Time series Foundation Model",
    "description": "HART alternates attention and RWKV blocks for non-autoregressive multi-step time-series forecasting, addressing long-horizon degradation associated with the proposed Placeholder Idling Decay mechanism. With 36M parameters, it achieves a long-horizon MASE of 0.752 on GIFT-Eval, comparable to 0.754 for Toto-2.0-1B.",
    "date": "2026-10-09",
    "tags": "Sequence",
    "img": "images/papers-images/img-20261009-1.jpg",
    "link": "https://arxiv.org/abs/2610.12883"
  },
  {
    "title": "Unifying day and night: Towards all-time image deraining via joint prior representation learning",
    "description": "ATID-Net combines depth and illumination cues with Wave-Shift and Cross-WKV in a Vision RWKV backbone. A single model removes rain streaks from both daytime and nighttime images.",
    "date": "2026-10-08",
    "tags": "Image",
    "img": "images/papers-images/img-20261008-1.jpg",
    "link": "https://doi.org/10.1016/j.eswa.2026.134672"
  },
  {
    "title": "RWKVHSI: Dual-Stream Recurrent Spectral–Spatial Evidence Fusion for Efficient Hyperspectral Image Classification",
    "description": "RWKVHSI uses separate WKV recurrences to model spectral sequences and spatial neighborhoods in hyperspectral images, then adaptively fuses the two streams. The authors test classification on Indian Pines, Houston2013, and WHU-Hi-LongKou.",
    "date": "2026-10-08",
    "tags": "Image",
    "img": "images/papers-images/img-20261008-2.jpg",
    "link": "https://doi.org/10.1109/JSTARS.2026.3741526"
  },
  {
    "title": "SGF-RWKV: Semantic-Guided and Frequency-Enhanced RWKV for Unified Medical Image Denoising",
    "description": "SGF-RWKV combines an RWKV backbone with CLIP-guided task-aware attention, Fourier-magnitude enhancement, and dilated multi-scale shifts for unified medical image denoising. Reported experiments across MRI, CT, ultrasound, OCT, and cryo-EM show an average PSNR improvement of 0.59 dB, alongside better SSIM and RMSE results than the compared methods.",
    "date": "2026-10-06",
    "tags": "Image",
    "img": "images/papers-images/img-20261006-1.jpg",
    "link": "https://doi.org/10.1109/JBHI.2026.3739849"
  },
  {
    "title": "Digital Twin-Enabled AQI Prediction Using a Hybrid TCN–RWKV Deep Learning Framework",
    "description": "A hybrid temporal convolution and RWKV model forecasts the air quality index. In the configuration tested, adding digital twin information yielded no improvement on any of the three forecasting metrics.",
    "date": "2026-10-01",
    "tags": "Sequence",
    "img": "images/papers-images/img-20261001-1.jpg",
    "link": "https://zenodo.org/records/23864619"
  },
  {
    "title": "Triplet-Block Diffusion RWKV",
    "description": "B³D-RWKV turns RWKV into a blockwise bidirectional discrete diffusion language model, scaling up to 7.2 billion parameters. Across eight tasks, the authors compare generation quality and speed and report average decoding throughput 1.6 times that of the comparison method.",
    "date": "2026-10",
    "tags": "Language",
    "img": "images/papers-images/img-20261024-1.jpg",
    "link": "https://aclanthology.org/2026.findings-emnlp.940/"
  },
  {
    "title": "Halved CLM Exposure Mitigates Late-Training Degradation in Small Recurrent Language Models",
    "description": "The authors vary the number of causal language modeling updates in the same RWKV-7 architecture and compare a reversed-mask training objective. Across three random seeds, fewer causal updates reduced the late-training drop in BLiMP scores.",
    "date": "2026-10",
    "tags": "Language",
    "img": "images/papers-images/img-20261029-1.jpg",
    "link": "https://aclanthology.org/2026.babylm-main.1/"
  },
  {
    "title": "NinaXander: Feasibility and Limits of Composing Frozen Language Models Across Architecture Families via a Shared Latent Space",
    "description": "NinaXander composes frozen RWKV-4-Raven-7B and Tulu-Pythia-6.9b layers with a single trained shared-latent adapter. A five-layer Pythia / 27-layer RWKV composition reduces Transformer KV-cache size by 84.4% relative to full Pythia, with multiple-choice accuracy not significantly different from RWKV. No composition matches Pythia's multiple-choice accuracy, and WikiText language modeling deteriorates sharply.",
    "date": "2026-09-29",
    "tags": "General",
    "img": "images/papers-images/img-20260929-1.jpg",
    "link": "https://arxiv.org/abs/2609.38261"
  },
  {
    "title": "E²I-VRWKV: Explicit EPI-Representation and Interaction-Aware Vision-RWKV for Light Field Semantic Segmentation",
    "description": "E²I-VRWKV incorporates epipolar plane geometry into Vision RWKV to model both spatial structure and changes in viewpoint. It achieves 86.55% mean intersection over union on UrbanLF-Real light field semantic segmentation.",
    "date": "2026-09-29",
    "tags": "Image",
    "img": "images/papers-images/img-20260929-2.jpg",
    "link": "https://proceedings.mlr.press/v306/zhang26bs.html"
  },
  {
    "title": "GW-VRWKV: Synergizing Global and Window-Based Local Perception in VRWKV for Hyperspectral Image Classification",
    "description": "GW-VRWKV combines global and window-based local VRWKV branches for hyperspectral image classification. An initial perception module strengthens spatial-spectral features, while bidirectional guidance fusion coordinates global channel information and local responses. Code and training logs are publicly available.",
    "date": "2026-09-28",
    "tags": "Image",
    "img": "images/papers-images/img-20260928-1.jpg",
    "link": "https://ieeexplore.ieee.org/abstract/document/11712166"
  },
  {
    "title": "Delayed Supervision for Test-Time Language Models",
    "description": "During post-training, delayed supervision adds simulator-grounded QA after long intervals of unrelated events, teaching test-time memory to retain facts and track revisions. It improves aggregate BABILong and single-needle RULER scores over event-only next-token training for LaCT and DeltaNet, with RWKV-7 evaluated separately. The study does not isolate delay as the sole cause of improvement.",
    "date": "2026-09-26",
    "tags": "Language",
    "img": "images/papers-images/img-20260926-1.jpg",
    "link": "https://arxiv.org/abs/2609.32312"
  },
  {
    "title": "FA-Diff: Leveraging Frequency-Aware RWKV Diffusion for OCT to Correlation-Stability Map Translation",
    "description": "FA-Diff translates OCT images into correlation-stability maps using a frequency-aware RWKV diffusion framework. Its multi-granularity shift and adaptive wavelet sub-band normalization improve global context modeling and reconstruction of fine elasticity-related textures.",
    "date": "2026-09-25",
    "tags": "Image",
    "img": "images/papers-images/img-20260925-1.jpg",
    "link": "https://link.springer.com/chapter/10.1007/978-3-032-38260-3_20"
  },
  {
    "title": "X2Bone: Reconstructing 3D Bone Structures from 2D Biplanar X-Rays via Cross-RWKV",
    "description": "X2Bone reconstructs 3D pelvic bone structures from biplanar X-rays. Cross-RWKV models long-range bidirectional interactions between views with linear complexity, and a view-aware 3D Expand module lifts fused features into volumetric space. Evaluation uses digitally reconstructed radiographs simulated from CTPelvic1K CT scans.",
    "date": "2026-09-25",
    "tags": "3D/4D",
    "img": "images/papers-images/img-20260925-2.jpg",
    "link": "https://link.springer.com/chapter/10.1007/978-3-032-38186-6_38"
  },
  {
    "title": "Real-World Dual-Pixel Raindrop Removal: A New Benchmark and Degradation-Adaptive RWKV Baseline",
    "description": "DRWKV incorporates cues from a dual-pixel sensor into its recurrent state to restore image regions obscured by raindrops. The authors collect day and night images at different light levels and raindrop intensities and evaluate the model on new and existing benchmarks.",
    "date": "2026-09-24",
    "tags": "Image",
    "img": "images/papers-images/img-20260924-1.jpg",
    "link": "https://openreview.net/forum?id=BPGDlHCoK4"
  },
  {
    "title": "Prism: Harmonizing Missing Modalities via Implicit Structural Alignment on Lightweight Pulse RWKV for Multimodal Crack Segmentation",
    "description": "Prism uses sparse gated propagation and uncertainty-aware fusion in Pulse RWKV to segment cracks when sensor data is missing. The authors evaluate three datasets and report an F1 score of 0.8217 with 90% of depth data missing.",
    "date": "2026-09-24",
    "tags": "Image",
    "img": "images/papers-images/img-20260924-2.jpg",
    "link": "https://neurips.cc/virtual/2026/loc/sydney/poster/150387"
  },
  {
    "title": "EngramState: Loadable Tool Priors for Efficient Function Calling",
    "description": "EngramState uses RWKV to encode tool definitions into recurrent states ahead of time. It reuses those states when generating function calls for a query. The authors evaluate on-device efficiency with DroidCall on a Galaxy S25 Ultra.",
    "date": "2026-09-24",
    "tags": "Language",
    "img": "images/papers-images/img-20260924-3.jpg",
    "link": "https://openreview.net/forum?id=ev5gqvsLa0"
  },
  {
    "title": "Solve One Problem with Another: When Linear Attention Meets Masked Diffusion",
    "description": "LaLanD uses bidirectional RWKV-7 as the denoising backbone of a masked diffusion language model. The authors train a 1.3B-parameter model from scratch on 120B DCLM tokens and evaluate language modeling on seven corpora and long-document reading.",
    "date": "2026-09-19",
    "tags": "Language",
    "img": "images/papers-images/img-20260919-1.jpg",
    "link": "https://openreview.net/forum?id=m0mmICi5Sd"
  },
  {
    "title": "What Do Separable Physics-Informed Neural Networks Need from a Recurrent Block?",
    "description": "S-RWKV adds a removable matrix memory to a physics-informed neural network. Across six benchmarks with fixed input encoding and training conditions, removing the memory reduced mean error on most of the scalar problems.",
    "date": "2026-09-18",
    "tags": "General",
    "img": "images/papers-images/img-20260918-1.jpg",
    "link": "https://openreview.net/forum?id=Q69YKV1Pgp"
  },
  {
    "title": "Beyond the Foreground: FOV-Aware Polyp Image Synthesis via Lesion-Guided Adaptive Mucosal Context Propagation",
    "description": "Four-directional Vision RWKV propagates polyp features along the mucosa inside the endoscope's field of view to synthesize training images for segmentation. With attention and gating held fixed, adding recurrent propagation lowered FID from 74.25 to 61.02.",
    "date": "2026-09-17",
    "tags": "Image",
    "img": "images/papers-images/img-20260917-1.jpg",
    "link": "https://arxiv.org/abs/2609.19966"
  },
  {
    "title": "RWPNet: A Receptance Weighted Key Value Based Deep Fusion Network for Pansharpening",
    "description": "RWPNet applies spatial-spectral RWKV modeling to pansharpening. Channel WKV captures cross-band dependencies, convolutional refinement preserves local details, and dual-branch cross-fusion exchanges panchromatic and multispectral features to improve spatial detail and spectral consistency.",
    "date": "2026-09-15",
    "tags": "Image",
    "img": "images/papers-images/img-20260915-1.jpg",
    "link": "https://ieeexplore.ieee.org/abstract/document/11691595"
  },
  {
    "title": "SRWKV: A Shape-Guided RWKV With Adaptive Receptive Fields for Efficient Medical Image Segmentation",
    "description": "SRWKV uses a predicted shape prior to guide RWKV token traversal during decoding, improving structural coherence in medical image segmentation. A deformable adaptive shift module adjusts token interactions to local anatomy, combining efficient global modeling with flexible receptive fields.",
    "date": "2026-09-03",
    "tags": "Image",
    "img": "images/papers-images/img-20260903-1.jpg",
    "link": "https://ieeexplore.ieee.org/abstract/document/11676832"
  },
  {
    "title": "A Lightweight Multimodal Spatiotemporal Learning Framework for Precipitation Nowcasting",
    "description": "An RWKV temporal module combines satellite navigation estimates of precipitable water with surface weather observations. The authors train on 2023 data and test multiple forecast horizons the following year at more than 100 stations in three provinces.",
    "date": "2026-09-02",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260902-1.jpg",
    "link": "https://doi.org/10.1109/JSTARS.2026.3729834"
  },
  {
    "title": "Structured Routing over Propagation Axes and Receptive Supports for Volumetric Medical Image Segmentation",
    "description": "VERSA uses V-BAR RWKV to propagate features in both directions along three spatial axes and learns how much to weight each direction. The study compares this approach with uniform aggregation on 12 public CT, MRI, and OCT segmentation benchmarks.",
    "date": "2026-09-01",
    "tags": "3D/4D",
    "img": "images/papers-images/img-20260901-1.jpg",
    "link": "https://openreview.net/forum?id=AR5UcvKrv0"
  },
  {
    "title": "FORMA: Feedback-Conditioned Spatial Memory for Field Forecasting",
    "description": "FORMA uses an RWKV-style recurrence to write feedback from observations into spatial memory. In experiments on sea surface temperature and Arctic sea ice, it reduced regional RMSE for 90-day temperature forecasts by 19.1% relative to a matched RWKV baseline.",
    "date": "2026-09-01",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260901-2.jpg",
    "link": "https://openreview.net/forum?id=TNG9ebPhtF"
  },
  {
    "title": "SANE: State Anomaly Neutralization for Stable Extreme-Context Delta-Rule Models",
    "description": "SANE identifies localized norm explosions in RWKV-7 during extreme-context extrapolation and applies adaptive tanh compression at chunk boundaries. It preserves parallel training structure, remains numerically stable over a 100M-token prefix, and retains functional reasoning while the uncompressed baseline overflows.",
    "date": "2026-08-25",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260825-1.jpg",
    "link": "https://arxiv.org/abs/2608.22354"
  },
  {
    "title": "TriAIF-RWKV: A Physiology-Guided Spatiotemporal Framework for Robust Arterial Input Function Selection in CT Perfusion Imaging",
    "description": "TriAIF-RWKV combines spatial vascular localization, Dilated-RWKV temporal modeling, and physiology-informed scoring for automated arterial input function selection in CT perfusion imaging. It improves waveform fidelity and downstream perfusion consistency, reaching a global waveform PCC of 0.973.",
    "date": "2026-08-22",
    "tags": "Image",
    "img": "images/papers-images/img-20260822-1.jpg",
    "link": "https://www.mdpi.com/1099-4300/28/9/944"
  },
  {
    "title": "CROWNFuse: Recurrent Cross-Modal Memory Interaction with Edge-Frequency Recalibration for Infrared and Visible Image Fusion",
    "description": "CROWNFuse introduces recurrent cross-modal memory interaction with edge-frequency recalibration for infrared and visible image fusion, using RWKV-inspired sequence modeling to preserve complementary detail across modalities.",
    "date": "2026-08-20",
    "tags": "Image",
    "img": "images/papers-images/img-20260820-1.jpg",
    "link": "https://www.sciencedirect.com/science/article/abs/pii/S0925231226022745"
  },
  {
    "title": "Topology-aware linear attention with deformable receptance for coronary artery segmentation",
    "description": "This work proposes topology-aware linear attention with deformable receptance for coronary artery segmentation, targeting efficient global context modeling while preserving vessel connectivity and fine anatomical boundaries.",
    "date": "2026-08-20",
    "tags": "Image",
    "img": "images/papers-images/img-20260820-2.jpg",
    "link": "https://www.sciencedirect.com/science/article/abs/pii/S0957417426029684"
  },
  {
    "title": "Stable autoregressive modelling of supercontinuum generation: A 1D-RWKV surrogate model with physical constraints",
    "description": "This work introduces a 1D-RWKV surrogate for supercontinuum generation that combines autoregressive rollout with a physical noise cutoff. The model predicts complex nonlinear spectra without downsampling, achieving an average NRMSE of 0.048 on 100 unseen test datasets while enabling fast, large-scale inference.",
    "date": "2026-08-18",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260818-1.jpg",
    "link": "https://www.sciencedirect.com/science/article/pii/S003039922601515X"
  },
  {
    "title": "HRWKV-Net: A Hybrid Receptance Weighted Key-Value Network for Remote Sensing Image Super-Resolution",
    "description": "HRWKV-Net combines bidirectional RWKV global modeling with window-based attention for remote sensing image super-resolution. Its Adaptive Cross-Scale Frequency Decomposition module bridges encoder and decoder features, improving reconstruction fidelity across multiple remote sensing benchmarks with efficient computation.",
    "date": "2026-08-18",
    "tags": "Image",
    "img": "images/papers-images/img-20260818-2.jpg",
    "link": "https://ieeexplore.ieee.org/abstract/document/11658542"
  },
  {
    "title": "HSI-FrFRWKV: Fractional Fourier RWKV for Cross-Scene Coastal Wetland Mapping on Hyperspectral Images",
    "description": "HSI-FrFRWKV combines fractional Fourier transform features with RWKV linear-complexity modeling for cross-scene coastal wetland mapping. Its amplitude-phase learning and replay-based self-distillation improve robustness to sensor and environmental domain shifts.",
    "date": "2026-08-17",
    "tags": "Image",
    "img": "images/papers-images/img-20260817-1.jpg",
    "link": "https://ieeexplore.ieee.org/abstract/document/11657448"
  },
  {
    "title": "IceRWKV: A Novel River Ice Segmentation Network Based on Context Clustering RWKV",
    "description": "IceRWKV is an efficient river ice segmentation network that combines context-clustering RWKV global-local modeling with a Geometry-Direction Co-sensing Module and Haar wavelet downsampling. It preserves irregular ice boundaries and high-frequency details while achieving 93.41% mIoU and 37.19 FPS on NWPU_YRCC_EX.",
    "date": "2026-08-10",
    "tags": "Image",
    "img": "images/papers-images/img-20260810-1.jpg",
    "link": "https://www.mdpi.com/2072-4292/18/16/2683"
  },
  {
    "title": "MSFusion: Multi-Scale Cross-Modal Fusion with Adaptive Attention for Multimodal Medical Image Fusion",
    "description": "MSFusion uses convolutions for local structure and Vision RWKV to exchange features across an image. Five-fold validation covers three modality pairs. Removing Vision RWKV reduced SSIM for CT–MRI fusion from 0.7251 to 0.6967.",
    "date": "2026-08-06",
    "tags": "Image",
    "img": "images/papers-images/img-20260806-1.jpg",
    "link": "https://doi.org/10.3390/bios16080423"
  },
  {
    "title": "Volute Scanning-Empowered Hierarchical RWKV for Robust Polyp Segmentation",
    "description": "This paper presents a hierarchical RWKV-in-RWKV framework for robust polyp segmentation. External and internal polyp-RWKV blocks model global semantics and fine details, while edge-aware WKV and volute scanning preserve spatial continuity and boundary quality.",
    "date": "2026-08-05",
    "tags": "Image",
    "img": "images/papers-images/img-20260805-1.jpg",
    "link": "https://ieeexplore.ieee.org/abstract/document/11643383"
  },
  {
    "title": "Learning to prefer: Reward-driven infrared-visible fusion via RWKV",
    "description": "Learning to Prefer introduces a reward-driven infrared-visible image fusion framework built around RWKV, using preference signals to guide the preservation of complementary thermal and visible details.",
    "date": "2026-08-04",
    "tags": "Image",
    "img": "images/papers-images/img-20260804-2.jpg",
    "link": "https://www.sciencedirect.com/science/article/pii/S1566253526005610"
  },
  {
    "title": "Compass: Degradation-Simulated Reciprocal Learning with Lightweight Needle RWKV for Multimodal Crack Segmentation under Missing Modalities",
    "description": "Compass is a lightweight multimodal crack segmentation framework designed for arbitrary missing-modality conditions. It combines degradation-simulated distillation, a Needle Block, and evidence topology-preserving fusion; Needle injects crack-orientation priors into WKV modulation to balance semantic completion, structural modeling, and uncertainty suppression with only 2.58M parameters.",
    "date": "2026-08-04",
    "tags": "Image",
    "img": "images/papers-images/img-20260804-1.jpg",
    "link": "https://arxiv.org/abs/2608.03559"
  },
  {
    "title": "VRWKV-DETR: Boosting high-resolution small object detection with linear attention and dense queries",
    "description": "VRWKV-DETR combines a Vision RWKV backbone with dense query selection for small-object detection. The detector achieved 40.5% AP on VisDrone and 53.3% AP on MS COCO.",
    "date": "2026-08",
    "tags": "Image",
    "img": "images/papers-images/img-20260818-3.jpg",
    "link": "https://doi.org/10.1016/j.eswa.2026.134086"
  },
  {
    "title": "Rethinking modality fusion: CT-assisted PET network for efficient 3D tumor segmentation",
    "description": "CAP-Net uses a CAP-RWKV branch to learn global features for 3D tumor segmentation, with PET as the primary input and CT providing complementary information. The authors compare accuracy, model size, and performance on small lesions across AutoPET, HECKTOR, and PSMA.",
    "date": "2026-08",
    "tags": "3D/4D",
    "img": "images/papers-images/img-20260807-1.jpg",
    "link": "https://doi.org/10.1016/j.inffus.2026.104690"
  },
  {
    "title": "RWKV-TS+: Adaptive Long-range Prompt for Multiple Time Series Tasks",
    "description": "RWKV-TS+ extends time-series modeling beyond a single batch without adding parameters. A patch feature collector, cross-batch temporal feature aggregator, and long-prompt operator carry historical batch states forward, improving long-range dependency modeling for forecasting, classification, anomaly detection, and imputation.",
    "date": "2026-07-27",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260727-2.png",
    "link": "https://ieeexplore.ieee.org/abstract/document/11625994"
  },
  {
    "title": "Single-fibre internal observability in lithium-ion batteries",
    "description": "This work combines a single fibre Bragg grating sensor with RWKV-7 inference to observe internal thermo-mechanical states in lithium-ion batteries in real time. Nine differentiable constraints spanning electrochemical heat generation, Bragg optics, heat transfer, energy conservation, and mechanical feasibility enable lightweight deployment for adaptive battery safety management.",
    "date": "2026-07-27",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260727-1.jpg",
    "link": "https://www.researchsquare.com/article/rs-10142450/v1"
  },
  {
    "title": "Enhancing Daily Runoff Prediction via Uniform Design and Meta-Learning Integrated Hyperparameter Optimization Embedded in Transformer",
    "description": "This paper presents UD-ML-Transformer for efficient daily runoff prediction under high-dimensional hyperparameter search. Uniform design creates configurations that cover the parameter space, a multilayer-perceptron meta-learner predicts promising combinations, and empirical validation selects the final setup to improve accuracy and tuning efficiency across multiple river basins.",
    "date": "2026-07-25",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260725-1.jpg",
    "link": "https://www.mdpi.com/2306-5338/13/8/201"
  },
  {
    "title": "CLUIE: Clustering-Aware Recurrent Propagation with Local Structural Compensation for Underwater Image Enhancement",
    "description": "CLUIE introduces a clustering-aware RWKV framework for underwater image enhancement. Semantic dynamic rearrangement replaces fixed scan paths with content-adaptive token trajectories, while dark-response-modulated local propagation restores neighborhood continuity lost during rearrangement, enabling adaptive long-range modeling across heterogeneous degradation regions.",
    "date": "2026-07-23",
    "tags": "Image",
    "img": "images/papers-images/img-20260723-1.jpg",
    "link": "https://arxiv.org/abs/2607.21467"
  },
  {
    "title": "Predictive Temporal Evidence Accumulation for Robust Motor Imagery EEG Decoding with CDBC-Net",
    "description": "CDBC-Net addresses temporal and cross-subject variation in motor-imagery EEG with a dual-branch contrastive framework. A spatial-spectral branch captures local sensorimotor rhythms, while an RWKV-based temporal branch preserves historical state; future-token regularization, view consistency, and cross-branch alignment improve subject-independent robustness.",
    "date": "2026-07-22",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260722-1.png",
    "link": "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7163019"
  },
  {
    "title": "DDLSR: Dual domain learning and Arbitrary-Upsample MRI Super-Resolution via Spectro-Spatial linear attention",
    "description": "DDLSR is a dual-domain framework for arbitrary-scale MRI super-resolution. It combines bidirectional WKV global modeling adapted to 2D medical images with an FFT frequency branch, jointly recovering anatomical structure and high-frequency detail while linear attention reduces the computation and memory required for high-resolution reconstruction.",
    "date": "2026-07-21",
    "tags": "Image",
    "img": "images/papers-images/img-20260721-1.jpg",
    "link": "https://www.sciencedirect.com/science/article/abs/pii/S1746809426016253"
  },
  {
    "title": "CMRWNet: Cross-Modal RWKV Network With Window-Guided Alignment for High-Fidelity Pansharpening",
    "description": "CMRWNet performs high-fidelity pansharpening with cross-modal RWKV fusion for spectrally stable panchromatic injection and precise multispectral-panchromatic alignment. PAN-RWKV uses prefix-decay scans along rows and columns to model global image context with linear complexity.",
    "date": "2026-07-17",
    "tags": "Image",
    "img": "images/papers-images/img-20260717-1.png",
    "link": "https://ieeexplore.ieee.org/abstract/document/11614160"
  },
  {
    "title": "Bone Stick Classification via Dual-view Parallel Vision Architecture",
    "description": "This method classifies archaeological bone sticks using two parallel Vision-RWKV branches for front and back views. Improved UNet++ segmentation isolates each artifact, and cooperative feature fusion combines both views, reaching 94.76% classification accuracy.",
    "date": "2026-07-17",
    "tags": "Image",
    "img": "images/papers-images/img-20260717-2.jpg",
    "link": "https://www.sciengine.com/QKW-CSandA/doi/10.15888/j.cnki.csa.010242"
  },
  {
    "title": "LB-RiR: Lateral and Boundary-Aware RWKV-in-RWKV for Esophageal OCT Segmentation",
    "description": "LB-RiR targets speckle noise, tissue folding, and weak boundaries in esophageal OCT images. Its axial-local and lateral-global strategy encodes depth changes within A-scans and bidirectionally models continuity across adjacent scans, while region-overlap, boundary-gradient, and topology-consistency losses improve tissue-layer segmentation.",
    "date": "2026-07-15",
    "tags": "Image",
    "img": "images/papers-images/img-20260715-3.jpg",
    "link": "https://ieeexplore.ieee.org/abstract/document/11610969"
  },
  {
    "title": "FreRWKV-Net: Frequency-Guided Efficient Sequence Modeling for Retinal Vessel Segmentation",
    "description": "FreRWKV-Net combines Vision RWKV's efficient long-range sequence modeling with discrete-wavelet frequency information and a dedicated scan strategy. The frequency-guided design strengthens representations of both fine capillaries and major vessels for multi-scale retinal vessel segmentation.",
    "date": "2026-07-15",
    "tags": "Image",
    "img": "images/papers-images/img-20260715-2.jpg",
    "link": "https://link.springer.com/chapter/10.1007/978-981-92-3495-0_14"
  },
  {
    "title": "HyperRWKV: Mimicking Human Visual Perception with Hypergraph RWKV for Medical Image Segmentation",
    "description": "HyperRWKV is a medical image segmentation architecture inspired by human visual perception. It pairs a U-Net encoder with a global-local RWKV decoder and uses multi-receptive-field hypergraphs to fuse spatial, frequency-domain, and multi-scale cues, preserving fine detail while efficiently modeling long-range context.",
    "date": "2026-07-15",
    "tags": "Image",
    "img": "images/papers-images/img-20260715-1.jpg",
    "link": "https://link.springer.com/chapter/10.1007/978-981-92-3495-0_2"
  },
  {
    "title": "SegRWKV: Fast and accurate biomedical image segmentation via a receptance-weighted key-value network",
    "description": "SegRWKV uses convolutions in the first three encoder stages and pretrained Vision RWKV in the final stage. After staged freezing and joint training, the authors compare segmentation accuracy, runtime, and GPU memory use across three imaging tasks.",
    "date": "2026-07-14",
    "tags": "Image",
    "img": "images/papers-images/img-20260714-1.jpg",
    "link": "https://academic.oup.com/jcde/article/13/8/196/8734299"
  },
  {
    "title": "Structural Calibration of Dual Stream Collaborative Cues Within a Lightweight RWKV Network for Pixel-Level Crack Segmentation",
    "description": "SD²RWKV adds dual-stream shifts and content-aware bidirectional modeling to Vision RWKV for pixel-level segmentation of irregular cracks. The model has about 1.11 million parameters and achieved an F1 score of 0.8403 on TUT.",
    "date": "2026-07-13",
    "tags": "Image",
    "img": "images/papers-images/img-20260713-1.jpg",
    "link": "https://doi.org/10.1109/tii.2026.3706792"
  },
    {
    "title": "One More Time: Revisiting Neural Quantum States from a Reinforcement Learning Perspective",
    "description": "This work proposes Proximal Wavefunction Optimization for neural quantum states and fine-tunes a 1.5B-parameter RWKV-7 model as an autoregressive NQS. RWKV supplies large-scale sequence modeling for wavefunction representation and stable optimization on the 1D Ising model.",
    "date": "2026-07-02",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260702-1.png",
    "link": "https://arxiv.org/abs/2607.02292"
  },
  {
    "title": "MG-RWKV: Multi-Grained Context-Aware RWKV for Temporal Forgery Localization",
    "description": "MG-RWKV uses RWKV's data-dependent state evolution for O(T) full-sequence temporal forgery localization. It adds bidirectional RWKV, multi-granularity mixture-of-experts routing, and cross-granularity consistency to capture global authentic context and abrupt forgery boundaries.",
    "date": "2026-07-01",
    "tags": "3D/4D",
    "img": "images/papers-images/img-20260701-1.png",
    "link": "https://arxiv.org/abs/2607.00902"
  },
  {
    "title": "Low-Latency Streaming Target Speech Extraction for Edge Devices Using RWKV Linear Attention",
    "description": "The authors adapt RWKV linear attention to extract a target speaker's voice from a mixture as audio arrives. The 3.18M-parameter model achieved a real-time factor of 0.31 on a single CPU core. The study also evaluates extraction under heavy noise.",
    "date": "2026-07",
    "tags": "Audio",
    "img": "images/papers-images/img-20260703-1.jpg",
    "link": "https://doi.org/10.1109/icicc71012.2026.11638014"
  },
  {
    "title": "Pengembangan Sistem Generator MIDI Berbasis Web Menggunakan Arsitektur RWKV",
    "description": "This paper builds a web-based MIDI melody generator on RWKV. MIDI note sequences are tokenized and modeled with RWKV to capture long-range musical dependencies efficiently, then integrated into a Gradio web interface for low-latency real-time generation.",
    "date": "2026-06-30",
    "tags": "Audio",
    "img": "images/papers-images/img-20260630-1.png",
    "link": "https://jurnal.ilmubersama.com/index.php/sudo/article/view/1777"
  },
  {
    "title": "SABRE: A Compression-Aware BF16 Accelerator for Neuromorphic Attention",
    "description": "SABRE combines low-rank compression with BF16 hardware acceleration for SpikeGPT's spiking RWKV recurrence. The authors measure the cost of different compression ratios and compare model performance before and after compression on WikiText-2 and SST-2.",
    "date": "2026-06-27",
    "tags": "General",
    "img": "images/papers-images/img-20260627-1.jpg",
    "link": "https://doi.org/10.1145/3801487.3801814"
  },
  {
    "title": "Distributed Engrammics: Gradient-Free Transfer of a Persistent Fast-Weight Associative State Between Agents",
    "description": "The authors fit a state mapping between two 1.5B-parameter RWKV-7 checkpoints. They load the recurrent state produced by one checkpoint into the other to test whether information learned from the context transfers between models.",
    "date": "2026-06-26",
    "tags": "General",
    "img": "images/papers-images/img-20260626-1.jpg",
    "link": "https://zenodo.org/records/20931468"
  },
  {
    "title": "ASSCG: Just-Right Gating over Chattering for Fast-Slow LLM Planning in Autonomous Driving",
    "description": "ASSCG builds an RWKV-based slow-system control gate for fast-slow autonomous-driving planners. It treats LLM invocation as sequential Query, Cache, or Drop decisions, reducing latency while improving closed-loop planning.",
    "date": "2026-06-24",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260624-1.png",
    "link": "https://arxiv.org/abs/2606.25509"
  },
  {
    "title": "SpatioPrompt: Learning Spatial Attention and Dynamic Prompts for Few-Shot Medical Image Anomaly Detection",
    "description": "SpatioPrompt combines spatial attention with prompts generated for each image. Its FewShotEnhancedRWKV decoder uses gated recurrence to turn image features into prompts for few-shot anomaly detection across three medical imaging tasks.",
    "date": "2026-06-24",
    "tags": "Image",
    "img": "images/papers-images/img-20260624-2.jpg",
    "link": "https://doi.org/10.1109/JBHI.2026.3706621"
  },
  {
    "title": "Learnable Contrastive Decoding for Dehallucination in LLMs",
    "description": "Learnable Contrastive Decoding reduces hallucinations without modifying the main language model's parameters. It dynamically selects RWKV intermediate layers with complementary semantics and uses attention-weighted fusion to contrast their distributions with the final layer during decoding, improving factuality, consistency, and generation diversity.",
    "date": "2026-06-21",
    "tags": "Language",
    "img": "images/papers-images/img-20260621-1.png",
    "link": "http://linklings.s3.amazonaws.com/organizations/WCCI/wcci2026/submissions/stype114/bFCz8-ijcnn_pap5163s2.pdf"
  },
  {
    "title": "Neural Events: Discrete Asynchronous Autoencoders for Event-Based Vision",
    "description": "Neural Events uses RWKV-7 inside a discrete asynchronous encoder. RWKV recursively updates local memory and produces per-event logits, which are quantized into neural events to compress event streams while preserving precise timing.",
    "date": "2026-06-18",
    "tags": "Image",
    "img": "images/papers-images/img-20260618-1.png",
    "link": "https://arxiv.org/abs/2606.19835"
  },
  {
    "title": "Synergizing Global Pattern Learning and Time Order Characterization in Mobile Channel Prediction: An RWKV-Based Approach",
    "description": "This paper uses RWKV as the backbone for mobile channel prediction. Its interleaved architecture learns multi-scale global channel patterns, while exponential decay encodes temporal order and causal dynamics for robust prediction.",
    "date": "2026-06-15",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260615-2.png",
    "link": "https://arxiv.org/abs/2606.16170"
  },
  {
    "title": "RWKV-CVM: Gated Cross-Variate Mixing for Multivariate Power Load Forecasting",
    "description": "RWKV-CVM extends RWKV-TS with a lightweight gated cross-variate mixing module. It selectively injects correlated variables such as weather and neighboring load zones while preserving the RWKV backbone's linear-time efficiency.",
    "date": "2026-06-15",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260615-1.png",
    "link": "https://www.mdpi.com/2673-4826/7/2/58"
  },
  {
    "title": "Random shuffle high-order RWKV for pan-sharpening",
    "description": "This paper builds a high-order random-shuffle pan-sharpening framework on vision RWKV. Random shuffle and inverse shuffle reduce directional bias in 2D dependency modeling, while WKV sharing and high-order channel mixing improve remote-sensing image fusion.",
    "date": "2026-06-10",
    "tags": "Image",
    "img": "images/papers-images/img-20260610-4.png",
    "link": "https://www.sciencedirect.com/science/article/pii/S1566253526004239"
  },
  {
    "title": "EGGROLL-IPO: Pluralistic Alignment via Decentralised Post-Training with Population Preferences",
    "description": "EGGROLL-IPO uses RWKV-7G 10.1B as the base policy for decentralized EGGROLL post-training. It introduces Online IPO loss as each worker's scalar fitness signal, so population preferences can guide RWKV policy updates more stably.",
    "date": "2026-06-10",
    "tags": "General",
    "img": "images/papers-images/img-20260610-3.png",
    "link": "https://openreview.net/forum?id=5P7ihyDNi8"
  },
  {
    "title": "Degradation-Aware Blind Light-Field Image Quality Assessment With Linear Attention",
    "description": "This work uses parameter-shared RWKV modules to model long-range spatial and angular dependencies in blind light-field image quality assessment, after estimating microlens reliability maps to suppress local degradation effects.",
    "date": "2026-06-10",
    "tags": "Image",
    "img": "images/papers-images/img-20260610-2.png",
    "link": "https://ieeexplore.ieee.org/abstract/document/11557154"
  },
  {
    "title": "Benchmarking Neural Speech Compression from a Rate-Distortion Perspective",
    "description": "ECC uses Conv-RWKV Mixture blocks for neural speech compression: CNN branches capture local time-frequency patterns, RWKV branches model long-range speech dependencies, and entropy-constrained optimization improves low-bitrate rate-distortion performance.",
    "date": "2026-06-10",
    "tags": "Audio",
    "img": "images/papers-images/img-20260610-1.png",
    "link": "https://arxiv.org/abs/2606.11631"
  },
  {
    "title": "Efficient RWKV-based Representation Learning for 3D Point Clouds",
    "description": "This paper designs P-RWKV and PointER to transfer RWKV-style sequence modeling to 3D point cloud representation learning. Local perception expansion and spatial context enhancement adapt RWKV to irregular geometry while reducing computation and latency.",
    "date": "2026-06-09",
    "tags": "3D/4D",
    "img": "images/papers-images/img-20260609-1.png",
    "link": "https://arxiv.org/abs/2606.10395"
  },
  {
    "title": "PathRWKV: Enhancing Whole Slide Image Inference with Asymmetric Recurrent Modeling",
    "description": "PathRWKV builds a whole-slide pathology model on RWKV. Its asymmetric recurrent design enables parallel training and constant-memory inference, while positional encoding and multi-task learning improve long-sequence, multi-scale WSI modeling.",
    "date": "2026-06-08",
    "tags": "Image",
    "img": "images/papers-images/img-20260608-2.png",
    "link": "https://arxiv.org/abs/2503.03199",
    "journal": {
      "name": "IEEE TMI",
      "link": "https://ieeexplore.ieee.org/abstract/document/11554093"
    }
  },
  {
    "title": "Fast and effective prediction of spatiotemporal nonlinear dynamics using the tailored RWKV architecture",
    "description": "This paper tailors RWKV for spatiotemporal nonlinear dynamics prediction, using its linear-complexity sequence modeling to learn multimode-fiber pulse propagation and capture long-range temporal-spatial dependencies with efficient inference.",
    "date": "2026-06-08",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260608-1.png",
    "link": "https://iopscience.iop.org/article/10.1088/2515-7647/ae79be/meta"
  },
  {
    "title": "PLM-NIDS: A Protocol-Language Model for Network Intrusion Detection from Raw Packet Sequences Using RWKV State-Space Models",
    "description": "This paper presents PLM-NIDS, a protocol-language model approach for network intrusion detection without deep packet inspection. It treats network flows as a language whose grammar is written entirely in L3/L4 packet metadata (length, inter-arrival time, TTL, TCP flags, hashed ports) and employs RWKV-4 state-space models to learn benign traffic structure from 344K unlabelled flows, achieving PR-AUC of 0.93 in zero-shot attack separation via per-flow perplexity scoring. The RWKV backbone's O(T) recurrent inference enables per-packet streaming at line rate without flow buffering while remaining inherently encryption-agnostic to TLS 1.3, QUIC, and future encrypted protocols.",
    "date": "2026-05-29",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260529-1.png",
    "link": "https://arxiv.org/abs/2606.00155"
  },
  {
    "title": "SANet: Structure-Aware Deep Unfolding Network for Face Super-Resolution with Global-Local Modeling",
    "description": "This paper proposes SANet, a structure-aware deep unfolding framework for face super-resolution that formulates face reconstruction as an explicit optimization problem and unfolds its iterative solution into an interpretable deep neural network. It embeds a structure-aware RWKV-based proximal operator leveraging linear-complexity architecture for efficient global context modeling within the unfolding stages, and designs a structure-aware deformable shift mechanism that dynamically adjusts spatial aggregation patterns based on facial structure to preserve fine-grained facial geometry details, outperforming state-of-the-art methods on benchmark datasets in both quantitative metrics and visual quality.",
    "date": "2026-05-27",
    "tags": "Image",
    "img": "images/papers-images/img-20260527-1.png",
    "link": "https://ieeexplore.ieee.org/abstract/document/11536060"
  },
  {
    "title": "HMS-RWKV: A Hybrid Multi-Scale Model with Spatial-Temporal Adaptive Fusion for Efficient WiFi Sensing",
    "description": "HMS-RWKV pairs a lightweight spatial branch with an RWKV temporal branch to recognize human activities from Wi-Fi signals. The released training code selects checkpoints by test-set accuracy, which affects how the reported scores can be interpreted.",
    "date": "2026-05-24",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260524-1.jpg",
    "link": "https://doi.org/10.1109/icc59461.2026.11586951"
  },
  {
    "title": "TemLo: Temporal-Local Synergy Enhanced RWKV for Audio-Visual Segmentation",
    "description": "This paper proposes TemLo, a temporal-local synergy enhanced RWKV framework for audio-visual segmentation. It introduces modality-specific RWKV encoders that capture salient spatial and temporal dynamics within each stream to reduce intra-modal noise and ambiguity, designs Acoustic Modulation Pyramid to facilitate structured audio-visual interactions at multiple spatiotemporal scales enriching visual representations with audio-aware semantics, and proposes Vision-guided Modality Injector for temporally consistent and semantically aligned reasoning, establishing new state-of-the-art on AVS benchmarks with absolute improvements of 10.28% in MJ and 3.66% in MF on MS3 dataset when employing PVT-v2 backbone.",
    "date": "2026-05-18",
    "tags": "General",
    "img": "images/papers-images/img-20260518-1.png",
    "link": "https://ieeexplore.ieee.org/abstract/document/11523565"
  },
  {
    title: "FRWKV+: Adaptive Periodic-Position Branch Interaction for Frequency-Space Linear Time Series Forecasting",
    description: "This paper proposes FRWKV+, an enhanced frequency-space time series forecasting model based on RWKV architecture. It introduces cross-branch gates to exchange contexts between real and imaginary frequency streams, and employs Adaptive PhaseGate mechanism with trust-controlled signed corrections for selective periodic-position interaction, achieving largest MSE winner coverage among FRWKV-family variants in matched-seed evaluations.",
    date: "2026-05-15",
    tags: "Sequence",
    img: "images/papers-images/img-20260515-1.png",
    link: "https://arxiv.org/abs/2605.15690"
  },
  {
    "title": "U-Shaped Diffusion-RWKV with Vision-Alignment for High-Fidelity Unsupervised Medical Image Translation",
    "description": "U-DiR uses a U-shaped RWKV network with skip connections as its diffusion backbone. Visual feature alignment and adversarial learning support translation between MRI and CT images using unpaired training data.",
    "date": "2026-05-15",
    "tags": "Image",
    "img": "images/papers-images/img-20260515-2.jpg",
    "link": "https://doi.org/10.1145/3804601.3804694"
  },
  {
    "title": "C2F-VRWKV: A Lightweight Clustering-Aware and Cross-Frequency-Enhanced Vision-RWKV Network for Ship Detection in Remote Sensing Scenarios",
    "description": "This paper proposes C2F-VRWKV, a lightweight clustering-aware and cross-frequency-enhanced Vision-RWKV network for efficient ship detection in remote sensing imagery. The C2-VRWKV backbone incorporates contextual clustering mechanism to aggregate local fine-grained morphological features within linear-complexity scanning paradigm, the cross-frequency fusion module employs frequency-guided cross-attention strategy to emphasize ship contours while suppressing environmental noise, and the dual-stream multifrequency attention module separates foreground ship features from background clutter using prior-guided mechanism, achieving 78.23% mAP with only 0.53M parameters on Airbus-Ship dataset.",
    "date": "2026-05-14",
    "tags": "Image",
    "img": "images/papers-images/img-20260514-2.png",
    "link": "https://ieeexplore.ieee.org/abstract/document/11520379"
  },
  {
    title: "SCRWKV: Ultra-Compact Structure-Calibrated Vision-RWKV for Topological Crack Segmentation",
    description: "This paper proposes SCRWKV, an ultra-compact structure-calibrated Vision-RWKV network for topological crack segmentation. The Structure-Field Encoder backbone integrates Adaptive Multi-scale Cascaded Modulator for texture enhancement and Structure-Calibrated Insight Unit with Geometry-guided Bidirectional Structure Transformation to capture topological correlations, achieving F1 score of 0.8428 with only 1.22M parameters on TUT dataset.",
    date: "2026-05-14",
    tags: "Image",
    img: "images/papers-images/img-20260514-1.png",
    link: "https://arxiv.org/abs/2605.14926"
  },
  {
    "title": "WriteSAE: Sparse Autoencoders for Recurrent State",
    "description": "WriteSAE trains sparse autoencoders to match a recurrent model's state update rule. On selected layers and heads of RWKV-7 1.5B, the authors measure how sparse features align with native write directions and compare the results with other recurrent architectures.",
    "date": "2026-05-12",
    "tags": "General",
    "img": "images/papers-images/img-20260512-1.jpg",
    "link": "https://arxiv.org/abs/2605.12770"
  },
  {
    title: "Wavelet-Decoupled Spatiotemporal Network for Stock Return Prediction",
    description: "This paper proposes WaveDSTN, a wavelet-decoupled spatiotemporal network for stock return prediction. It leverages wavelet transformation to decompose stock returns into high-frequency (short-term fluctuations) and low-frequency (long-term trends) components, and incorporates Dual-Path Spatiotemporal Encoder to capture temporal dependencies and cross-stock information propagation while preserving causal structure.",
    date: "2026-05-07",
    tags: "Sequence",
    img: "images/papers-images/img-20260507-1.png",
    link: "https://www.mdpi.com/1099-4300/28/5/548"
  },
  {
    "title": "Indoor Road Positioning Based on RWKV-TS",
    "description": "RWKV-TS estimates indoor position from sequences of inertial measurements, nonvisual landmarks, and Wi-Fi fingerprints. It achieved mean positioning errors of 4.245 m and 4.171 m in two underground garages.",
    "date": "2026-05-01",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260501-1.jpg",
    "link": "https://link.springer.com/chapter/10.1007/978-981-95-3316-9_23"
  },
  {
    "title": "STAR-UNet: Multi-Branch Parallel Fusion and Global Sequential Spatial Adaptive Learning for Retinal Vessel Segmentation",
    "description": "STAR-UNet runs rotational convolutions and Vision RWKV in parallel to capture vessel orientation and long-range spatial dependencies. It combines these features to produce pixel-level retinal vessel masks.",
    "date": "2026-05",
    "tags": "Image",
    "img": "images/papers-images/img-20260522-1.jpg",
    "link": "https://doi.org/10.1109/cvidl70130.2026.11637506"
  },
  {
    "title": "RWKV-Enhanced Infrared and Visible Image Fusion: Capturing Long-Range Dependencies with Cross-Modality Correlations",
    "description": "The fusion network uses both spatial and channel RWKV to combine information about objects in infrared images with textures from visible-light images. The authors evaluate the fused images on MSRS.",
    "date": "2026-05",
    "tags": "Image",
    "img": "images/papers-images/img-20260522-2.jpg",
    "link": "https://doi.org/10.1109/prmvai70103.2026.11605729"
  },
  {
    "title": "MF-RWKV: A Multi-Scale Feature Fusion Network Based on RWKV for Brain Tumor Image Segmentation",
    "description": "MF-RWKV combines RWKV feature modeling with multiscale fusion to segment brain tumors and delineate their boundaries. The authors evaluate segmentation performance on two brain tumor imaging datasets.",
    "date": "2026-05",
    "tags": "Image",
    "img": "images/papers-images/img-20260522-3.jpg",
    "link": "https://doi.org/10.1109/cvidl70130.2026.11637895"
  },
  {
    title: "Rapid and High-Accuracy Three-Dimensional Airborne Transient Electromagnetic Forward Modeling Based on Machine Learning",
    description: "This paper proposes a deep learning approach for rapid and high-accuracy 3D airborne transient electromagnetic (ATEM) forward modeling. Based on RWKV architecture, it employs bidirectional weighted key value (Bi-WKV) mechanism to capture geometric relationships and structural continuity in 3D geoelectric distributions with linear complexity, and introduces transceiver altitude modulation mechanism to handle altitude-induced variations, achieving fast modeling under 1s with high precision.",
    date: "2026-04-29",
    tags: "3D/4D",
    img: "images/papers-images/img-20260429-1.png",
    link: "https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2025JH001181"
  },
  {
    "title": "Spec-RWKV: A Spectrum-Guided Multi-Scale Recurrent Modeling Framework for Multi-Center Resting-State fMRI-Assisted Diagnosis",
    "description": "This paper proposes Spec-RWKV, a spectrum-guided multi-scale recurrent modeling framework for multi-center resting-state fMRI-assisted diagnosis. Based on RWKV architecture, it explicitly models physical sampling intervals and jointly coordinates temporal-spectral information across scales, showing competitive performance on ABIDE-I and ADHD-200 datasets with robustness to TR perturbations.",
    "date": "2026-04-24",
    "tags": "Image",
    "img": "images/papers-images/img-20260424-1.png",
    "link": "https://www.mdpi.com/2076-3425/16/5/455"
  },
  {
    "title": "Research on Specific Domain Terminology Extraction and QA Pair Generation Based on Large Language Models",
    "description": "The authors use state tuning to adapt RWKV-v6-12B to terminology extraction from specialist texts. They use the extracted terms and question–answer pairs for domain adaptation.",
    "date": "2026-04-24",
    "tags": "Language",
    "img": "images/papers-images/img-20260424-2.jpg",
    "link": "https://doi.org/10.1145/3829441.3829510"
  },
  {
    "title": "HA-ViTNet: Dual-Domain Collaborative Learning for Semantic Segmentation of High-Resolution Remote Sensing Images",
    "description": "This paper proposes HA-ViTNet, a dual-domain collaborative framework for high-resolution remote sensing image segmentation. It designs Spatial RWKV Attention Block to simulate temporal dependencies within spatial sequences for pseudo-temporal modeling, feeding global context back into spatial stream to balance local detail preservation and global semantic understanding.",
    "date": "2026-04-21",
    "tags": "Image",
    "img": "images/papers-images/img-20260421-2.png",
    "link": "https://ieeexplore.ieee.org/abstract/document/11461799"
  },
  {
    "title": "Enhance Deformation-Tolerant Unsupervised Infrared and Visible Image Fusion via Hybrid Feature Representation Learning",
    "description": "This paper proposes a deformation-tolerant infrared and visible image fusion method. It designs a dynamic hybrid encoder combining CNN adaptive weight features with Vision-RWKV variant model to achieve feature abstraction from local feature perception to global context modeling, with high-precision multi-scale feature alignment through implicit feature-level alignment decoder.",
    "date": "2026-04-21",
    "tags": "Image",
    "img": "images/papers-images/img-20260421-1.png",
    "link": "https://ieeexplore.ieee.org/abstract/document/11463142"
  },
  {
    "title": "DCAF: Dynamic Affective Consistency-Aware Fusion with Disentangled Modality Representations for Multimodal Sentiment Analysis",
    "description": "This paper proposes DCAF (Dynamic Affective Consistency-Aware Fusion) framework addressing modality gaps and affective conflicts in multimodal sentiment analysis. It employs Cross-modal Orthogonal Decoupling Learning (CODL) with Trimodal Cross-Attention mechanism and supervised contrastive objectives to bridge modality gaps, and designs Consistency-guided Unimodal Label Derivation (CULD) under dual-plane geometric constraints to mitigate intra-sample affective conflicts, achieving SOTA results on three benchmarks via RWKV's linear efficiency.",
    "date": "2026-04-20",
    "tags": "Language",
    "img": "images/papers-images/img-20260420-2.png",
    "link": "https://www.sciencedirect.com/science/article/abs/pii/S0925231226010520"
  },
  {
    "title": "Trifusion-RWKV for Complex Degradation Restoration in Library and Archive Environments",
    "description": "This paper proposes TriFusion-RWKV for library and archive image restoration. The core Fusion-RWKV module contains three parallel branches: frequency-adaptive branch for illumination correction, multi-scale dilated attention branch for blur suppression, and dynamic LUT branch for color restoration, refined by RWKV-style gating and feed-forward networks, achieving 23.99dB PSNR with only 9.17M parameters.",
    "date": "2026-04-20",
    "tags": "Image",
    "img": "images/papers-images/img-20260420-1.png",
    "link": "https://fyust.edu.cn/gjhyqk/cscwd2026/papers/paper_589.pdf"
  },
  {
    "title": "Lightweight Spatio-Temporal Modeling via Temporally Shifted Distillation for Real-Time Accident Anticipation",
    "description": "The authors train an accident anticipation model on driving videos using temporally shifted distillation. RepMixer encodes spatial features and an RWKV-derived module tracks changes over time. The study evaluates advance warning on real driving footage and runtime on a Jetson Orin Nano.",
    "date": "2026-04-20",
    "tags": "3D/4D",
    "img": "images/papers-images/img-20260420-3.jpg",
    "link": "https://proceedings.iclr.cc/paper_files/paper/2026/hash/cd6bca5b49813ec04556cd37eecb87dd-Abstract-Conference.html"
  },
  {
    "title": "PestVL-Net: Enabling Multimodal Pest Learning via Fine-grained Vision-Language Interaction",
    "description": "This paper presents PestVL-Net, a novel vision-language framework for pest recognition that utilizes RWKV architecture in the visual pathway with saliency-guided adaptive window partitioning to model fine-grained visual characteristics of pests. Combined with MLLM priors and multimodal Chain-of-Thought reasoning, it enables fine-grained multimodal pest learning.",
    "date": "2026-04-19",
    "tags": "Image",
    "img": "images/papers-images/img-20260419-1.png",
    "link": "https://arxiv.org/abs/2604.17278"
  },
  {
    "title": "RWKV4Rec: RWKV-Based Personalized Sequential Recommendation Model",
    "description": "This paper proposes RWKV4Rec, the first application of RWKV to sequential recommendation tasks. It leverages RWKV's efficient long-sequence processing capability and linear computational complexity, designing item-RWKV block module and Low-Rank TimeMix based on LoRA technology to adaptively assign weights to historical items, achieving 1.80-3.76% improvements in NDCG@10 on four benchmark datasets.",
    "date": "2026-04-18",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260418-1.png",
    "link": "https://dl.acm.org/doi/abs/10.1145/3810245"
  },
  {
    "title": "Multigrain-aware Semantic Prototype Scanning and Tri-Token Prompt Learning Embraced High-Order RWKV for Pan-Sharpening",
    "description": "This paper proposes a multigrain-aware semantic prototype scanning method for pan-sharpening built upon high-order RWKV architecture. It introduces semantic-driven scanning strategy using locality-sensitive hashing to construct multigrain semantic prototypes for context-aware token reordering, combined with tri-token prompt learning mechanism to enhance global interaction consistency.",
    "date": "2026-04-16",
    "tags": "Image",
    "img": "images/papers-images/img-20260416-1.png",
    "link": "https://arxiv.org/abs/2604.14622"
  },
  {
    "title": "PHMRNet: Persistent Homology Based Mamba-RWKV Network for LiDAR Place Recognition",
    "description": "This paper proposes PHMRNet, a persistent homology-based Mamba-RWKV network for LiDAR place recognition. It integrates topological information extracted by persistent homology as topology-aware sampling channels to compensate for geometric details lost in 2D range view projection, and introduces spatiotemporal fusion module to link topological and RV features across consecutive frames for improved spatiotemporal consistency, significantly enhancing descriptor robustness on public datasets.",
    "date": "2026-04-13",
    "tags": "3D/4D",
    "img": "images/papers-images/img-20260413-1.png",
    "link": "https://ieeexplore.ieee.org/abstract/document/11480752"
  },
  {
    "title": "Enhanced X-ray image denoising via the synergy of linear attention and convolution",
    "description": "XDenoiser uses convolutions to extract local detail and RWKV to model global structure in security screening X-ray images. It combines these representations to suppress noise.",
    "date": "2026-04-10",
    "tags": "Image",
    "img": "images/papers-images/img-20260410-1.jpg",
    "link": "https://doi.org/10.1177/08953996261439076"
  },
  {
    "title": "RWKVFUSE: Parallel Encoders Network for Medical Image Segmentation",
    "description": "RWKVFUSE combines two parallel encoders for medical image segmentation. Vision RWKV captures long-range dependencies and a convolutional encoder preserves fine spatial structure. The authors evaluate their fusion across imaging modalities.",
    "date": "2026-04-08",
    "tags": "Image",
    "img": "images/papers-images/img-20260408-1.jpg",
    "link": "https://doi.org/10.1109/ISBI61048.2026.11515577"
  },
  {
    "title": "RICEFuse: A RWKV-based information complementarity enhancement network for infrared-visible image fusion",
    "description": "This paper proposes the RICEFuse robust infrared and color image fusion framework, embedding RWKV as a sequence feature extraction module in the image feature decoding branch, enhancing long-distance feature dependency modeling capabilities and improving image fusion quality and robustness.",
    "date": "2026-04-06",
    "tags": "Image",
    "img": "images/papers-images/img-20260406-1.png",
    "link": "https://www.sciencedirect.com/science/article/abs/pii/S1350449526001945"
  },
  {
    "title": "Learning the Signature of Memorization in Autoregressive Language Models",
    "description": "This paper validates the transferable membership inference attack method LT-MIA on RWKV-4 linear attention model, achieving 0.972 AUC performance, proving that language models optimized via gradient descent on cross-entropy loss have a universal memorization feature signature independent of specific architecture.",
    "date": "2026-04-03",
    "tags": "Language",
    "img": "images/papers-images/img-20260403-1.png",
    "link": "https://arxiv.org/abs/2604.03199"
  },
  {
    "title": "A Novel Method for Infrared Small Target Detection Based on Improved Visual RWKV",
    "description": "RWKV-ISTD pairs a wavelet-enhanced Vision RWKV encoder with a convolutional branch to represent small objects and their surroundings in infrared images. The authors evaluate the detector on two infrared imaging datasets.",
    "date": "2026-04-01",
    "tags": "Image",
    "img": "images/papers-images/img-20260401-1.jpg",
    "link": "https://wjfz.cbpt.cnki.net/portal/journal/portal/client/paper/99c50f86b68f5c43ace99529fae54075"
  },
  {
    "title": "Belief-State RWKV for Reinforcement Learning under Partial Observability",
    "description": "The authors represent RWKV-style recurrent accumulators as a belief state with a mean and an uncertainty estimate. Both the policy and value function read this state. Experiments in environments with hidden noise test how the recurrence affects decisions.",
    "date": "2026-04-01",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260401-2.jpg",
    "link": "https://arxiv.org/abs/2604.09671"
  },
  {
    "title": "CEEMDAN–SSA–RWKV–SMA: A Robust Hybrid Model for Long-Term Wind Speed Forecasting in India",
    "description": "The authors decompose and denoise wind speed measurements, forecast each component with RWKV, and combine the forecasts. A slime mould optimization algorithm selects parameters for the forecasting model.",
    "date": "2026-03-31",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260331-1.jpg",
    "link": "https://thesai.org/Publications/ViewPaper?Volume=17&Issue=3&Code=IJACSA&SerialNo=35"
  },
  {
    "title": "MD-RWKV-UNet: Scale-Aware Anatomical Encoding with Cross-Stage Fusion for Multi-Organ Segmentation",
    "description": "This paper introduces MD-RWKV-UNet for multi-organ segmentation, which uses MD-RWKV dual-path module integrating deformable spatial shifts and RWKV mechanism. Combined with cross-stage dual-attention fusion strategy, it improves small organ segmentation accuracy by 9.2% on Synapse and ACDC datasets.",
    "date": "2026-03-27",
    "tags": "Image",
    "img": "images/papers-images/img-20260327-1.png",
    "link": "https://arxiv.org/abs/2603.27261"
  },
  {
    "title": "Concrete Dam Deformation Prediction Model Research Based on RWKV-TS",
    "description": "The authors train RWKV-TS on monitoring data from a concrete arch dam to predict its displacement. They compare its forecasting errors with those of other time-series models.",
    "date": "2026-03-27",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260327-2.jpg",
    "link": "https://whyc.cbpt.cnki.net/portal/journal/portal/client/paper/bf5baed97a5415ddb0139a8a693f1dfb"
  },
  {
    "title": "A novel TV-FEM-RWKV-TS hybrid framework for aging prediction of PEMFCs under static and quasi-dynamic conditions",
    "description": "This paper proposes the TV-FEM-RWKV-TS time series prediction model, embedding RWKV modules into the time series prediction backbone network, combined with finite element method to decompose temporal features, improving long-term time series prediction accuracy and reducing computational complexity.",
    "date": "2026-03-26",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260326-3.png",
    "link": "https://www.sciencedirect.com/science/article/abs/pii/S0360319926012255"
  },
  {
    "title": "MMCGR: A multimodal cascaded gated fusion RWKV-based model for emotion recognition in conversations",
    "description": "This paper proposes the MMCGR multi-modal contrastive graph reasoning framework, using RWKV as a sequence encoder embedded in the multi-modal feature processing branch, enhancing cross-modal temporal correlation modeling capabilities and improving inference accuracy for multi-modal tasks.",
    "date": "2026-03-26",
    "tags": "General",
    "img": "images/papers-images/img-20260326-2.png",
    "link": "https://www.sciencedirect.com/science/article/abs/pii/S0925231226008210"
  },
  {
    "title": "Towards Controllable Low-Light Image Enhancement: A Continuous Multi-illumination Dataset and Efficient State Space Framework",
    "description": "This paper proposes CLE-RWKV, a controllable low-light enhancement framework that applies RWKV state space model to dense prediction tasks. It uses space-to-depth strategy to fold neighborhood information into channel dimensions, achieving 2.1dB higher PSNR on 7 benchmark datasets and supporting controllable brightness adjustment.",
    "date": "2026-03-26",
    "tags": "Image",
    "img": "images/papers-images/img-20260326-1.png",
    "link": "https://arxiv.org/abs/2603.25296"
  },
  {
    "title": "RWKV-CD: A Vision-RWKV Framework for Building Change Detection From Remotely Sensed Imagery",
    "description": "RWKV-CD uses VRWKV6 to encode remotely sensed images of the same area at two points in time and detect changes in buildings. Among five backbones tested in the same detector, VRWKV6 achieved the highest F1 and IoU on all three datasets.",
    "date": "2026-03-26",
    "tags": "Image",
    "img": "images/papers-images/img-20260326-4.jpg",
    "link": "https://doi.org/10.1109/JSTARS.2026.3677839"
  },
  {
    "title": "SCEAF-UNet: Medical image segmentation based on spatial-channel feature enhancement and adaptive fusion",
    "description": "This paper integrates the SCEAF module into the decoder of RWKV-UNet backbone for medical image segmentation. The module uses parallel multi-scale spatial attention gated block and channel attention modulation block, combined with edge attention fusion module, improving segmentation accuracy by 6.3% on Synapse and ACDC datasets.",
    "date": "2026-03-25",
    "tags": "Image",
    "img": "images/papers-images/img-20260325-1.png",
    "link": "https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0345538"
  },
  {
    "title": "StateLinFormer: Stateful Training Enhancing Long-term Memory in Navigation",
    "description": "This paper embeds RWKV linear attention mechanism into the StateLinFormer navigation model, replacing the attention module of traditional Transformers. Combined with stateful training paradigm that preserves memory states across batches, it achieves 28% higher navigation performance in MAZE and ProcTHOR environments, supporting infinite-length sequence reasoning.",
    "date": "2026-03-24",
    "tags": "3D/4D",
    "img": "images/papers-images/img-20260324-1.png",
    "link": "https://arxiv.org/abs/2603.23571"
  },
  {
    "title": "Real-Frequency Correlation Functions from Neural Quantum States via Operator Lanczos Approach",
    "description": "This paper proposes a neural quantum state model based on RWKV architecture for solving real-frequency correlation functions. It embeds RWKV temporal modules to handle operator evolution processes, combined with the Operator Lanczos method to significantly improve calculation accuracy and efficiency, reducing memory overhead by 70% in many-body physical system simulations.",
    "date": "2026-03-19",
    "tags": "General",
    "img": "images/papers-images/img-20260319-1.png",
    "link": "https://www.researchsquare.com/article/rs-8976411/v1"
  },
  {
    "title": "Beyond Quadratic: Linear-Time Change Detection with RWKV",
    "description": "This paper introduces ChangeRWKV, an efficient remote sensing change detection architecture built on the RWKV framework. It combines Transformer-like parallelizable training with RNN-like linear-time inference, using a hierarchical RWKV encoder and Spatial-Temporal Fusion Module to achieve state-of-the-art performance on the LEVIR-CD benchmark with significantly reduced parameters and FLOPs.",
    "date": "2026-03-14",
    "tags": "Image",
    "img": "images/papers-images/img-20260314-1.png",
    "link": "https://ojs.aaai.org/index.php/AAAI/article/view/38167"
  },
  {
    "title": "PoseRWGCN: an attention-free dual-stream RWKV–GCN architecture for real-time 3D human pose estimation",
    "description": "This paper presents PoseRWGCN, an attention-free dual-stream architecture for real-time 3D human pose estimation. The RWKV stream acts as the global temporal feature modeling branch, capturing long-range temporal dependencies via a recursive gating mechanism, which is adaptively fused with local spatial features from the GCN stream, achieving 62.1% FLOPs reduction and 0.6mm accuracy improvement.",
    "date": "2026-03-09",
    "tags": "3D/4D",
    "img": "images/papers-images/img-20260309-1.png",
    "link": "https://link.springer.com/article/10.1007/s40747-026-02239-x"
  },
  {
    "title": "Why Are Linear RNNs More Parallelizable?",
    "description": "This paper provides a theoretical explanation for the parallelizability of Linear RNNs (LRNNs) by connecting them to complexity classes. It proves that LRNNs can be viewed as log-depth arithmetic circuits, while nonlinear RNNs face fundamental parallelization barriers due to solving L-complete problems. The work also identifies expressivity differences between popular LRNN variants.",
    "date": "2026-03-04",
    "tags": "General",
    "img": "images/papers-images/img-20260304-2.png",
    "link": "https://arxiv.org/abs/2603.03612"
  },
  {
    "title": "A multi-prior fusion phase unwrapping method based on RwkvU-Net in digital holography",
    "description": "This paper proposes a RwkvU-Net architecture for digital holography phase unwrapping. It stacks Vision-RWKV modules as the encoder in the backbone network, combining CNN's local feature extraction capability to model global context information, improving phase unwrapping accuracy and robustness under complex noise conditions.",
    "date": "2026-03-04",
    "tags": "Image",
    "img": "images/papers-images/img-20260304-1.png",
    "link": "https://www.sciencedirect.com/science/article/abs/pii/S0143816626001119"
  },
  {
    "title": "ZR²ViM: a recursive vision Mamba model for boundary-preserving medical image segmentation",
    "description": "ZR²ViM adds a zigzag WKV scan to a vision Mamba model for medical image segmentation. With the rest of the architecture held fixed, the new scan improved Dice over bidirectional WKV on both ISIC18 and Synapse.",
    "date": "2026-03-04",
    "tags": "Image",
    "img": "images/papers-images/img-20260304-3.jpg",
    "link": "https://doi.org/10.3389/fbinf.2026.1768786"
  },
  {
    "title": "Research on MCUVLM-RWKV Vision-Language Model Based on STM32 Microcontroller",
    "description": "MCUVLM-RWKV progressively writes visual features into an RWKV decoder's recurrent state to generate Chinese image captions on an STM32 microcontroller. The 1.02M-parameter model used 1.22 MB of peak inference memory in experiments spanning ten predefined scene categories.",
    "date": "2026-02-28",
    "tags": "General",
    "img": "images/papers-images/img-20260228-1.jpg",
    "link": "https://cjournal.hep.com.cn/1673-3193/CN/10.62756/jnuc.issn.1673-3193.2025.09.0014"
  },
  {
    title: "RWKV-Inspired Multi-modal Relation Modeling for Vision-Language Tracking",
    description: "This paper proposes RrmTrack, a vision-language tracking framework based on RWKV. It introduces an RWKV-inspired modality interaction method: drawing on RWKV architecture to design a time mixing module for modeling relationships between language sequence information and image features, drawing on RWKV architecture to design a channel mixing module for facilitating information interaction between images, and leveraging RWKV's parallel training, linear attention mechanism, and efficient RNN inference characteristics to achieve accurate and fast target localization on multiple vision-language tracking benchmarks.",
    date: "2026-02-27",
    tags: "Image",
    img: "images/papers-images/img-20260227-1.png",
    link: "https://ieeexplore.ieee.org/abstract/document/11417442"
  },
  {
    "title": "OmniZip: Learning a Unified and Lightweight Lossless Compressor for Multi-Modal Data",
    "description": "This paper proposes OmniZip, a unified lightweight lossless compressor for multi-modal data including images, text, speech, tactile data, databases, and gene sequences. It incorporates a modality-unified tokenizer, modality-routing context learning mechanism, and modality-routing feedforward design, achieving up to 62% higher compression efficiency than gzip across various datasets and supporting near real-time inference on edge devices.",
    "date": "2026-02-25",
    "tags": "General",
    "img": "images/papers-images/img-20260225-1.png",
    "link": "https://arxiv.org/abs/2602.22286"
  },
  {
    title: "A high-performance defect detection for titanium strip via receptance weighted key value architecture-inspired context modeling and hierarchical differential fusion",
    description: "This paper proposes RHD-Net, introducing a C2-RWKV module inspired by the RWKV architecture for titanium strip defect detection. It reconstructs RWKV's time and channel mixing units as 2D spatial-channel mixing units, achieving selective dynamic accumulation of image features with linear complexity, and uses BDFM and HAFM modules for multi-scale and elongated defect detection.",
    date: "2026-02-24",
    tags: "Image",
    img: "images/papers-images/img-20260224-1.png",
    link: "https://www.sciencedirect.com/science/article/abs/pii/S0952197626003799"
  },
  {
    "title": "End-to-End Optimized Lossless Hyperspectral Image Compression With Bit Partition",
    "description": "The authors use RWKV to model dependencies across spectral bands and estimate probabilities for entropy coding. They combine spectral, spatial, and bit-plane information and evaluate lossless compression on HyspecNet-11K.",
    "date": "2026-02-24",
    "tags": "Image",
    "img": "images/papers-images/img-20260224-2.jpg",
    "link": "https://doi.org/10.1109/TGRS.2026.3667533"
  },
  {
    title: "Pre-trained multi-scale RWKV-GCN for multivariate time series forecasting",
    description: "This work proposes a two-stage framework PMSRWKV-GCN. In the first stage, after FFT preprocessing, RWKV learns clean temporal representations via self-supervised pre-training. In the second stage, GCN leverages spatial structure, improving multivariate time series forecasting performance.",
    date: "2026-02-23",
    tags: "Sequence",
    img: "images/papers-images/img-20260223-1.png",
    link: "https://link.springer.com/article/10.1038/s41598-026-41091-4"
  },
  {
    title: "Serialized PointRWKV: A Serialized RWKV-like Model Employing Feature-Based Masked Autoencoders for Point Cloud Analysis",
    description: "This paper proposes Serialized PointRWKV, a novel RWKV extension for point cloud tasks. It designs a rotation-invariant reordering algorithm to serialize point clouds, modifies RWKV with neighborhood interpolation and global attention, and introduces feature-space MAE pre-training, achieving 95.13% and 94.6% accuracy on ScanObjectNN and ModelNet40.",
    date: "2026-02-18",
    tags: "3D/4D",
    img: "images/papers-images/img-20260218-1.png",
    link: "https://ieeexplore.ieee.org/document/11399627"
  },
  {
    title: "scMix: Learning Temporal Dynamics of Gene Expression under Irregular Time Intervals",
    description: "This work extends the RWKV architecture to propose Delta-RWKV blocks. Through Delta-Time Mixing, it incorporates time intervals Δt into the decay term, processing single-cell sequencing data with irregular time intervals to model the temporal dynamics of gene expression.",
    date: "2026-02-15",
    tags: "Sequence",
    img: "images/papers-images/img-20260215-1.png",
    link: "https://academic.oup.com/bioinformatics/advance-article/doi/10.1093/bioinformatics/btag080/8487133"
  },
  {
    "title": "MS-RWKV-UNet: Multi-Head Scan Receptance Weighted Key Value UNet for Medical Image Segmentation",
    "description": "MS-RWKV-UNet adapts RWKV's multi-head scanning, boundary padding, and token shifts to two-dimensional images. The authors train separate configurations to compare the effects of scan direction and boundary handling on medical image segmentation.",
    "date": "2026-02-11",
    "tags": "Image",
    "img": "images/papers-images/img-20260211-1.jpg",
    "link": "https://wujns.whu.edu.cn/zh/article/doi/10.1051/wujns/2026311001/"
  },
  {
    title: "MMSegRWKV: Enhancing Multimodal MRI Segmentation for Internet of Medical Things-Enabled Healthcare with RWKV-Inspired Architectures",
    description: "This paper proposes MMSegRWKV, combining RWKV with a U-shaped architecture for multimodal MRI segmentation. It uses DV-WKV to model bidirectional spatio-temporal dependencies within dynamic short-time windows, and employs ResFM to explicitly model second-order cross-modal interactions, improving segmentation accuracy.",
    date: "2026-02-06",
    tags: "3D/4D",
    img: "images/papers-images/img-20260206-1.png",
    link: "https://ieeexplore.ieee.org/abstract/document/11373528"
  },
  {
    "title": "SCIAU-Net: A Spatial-Spectral Cross-Modal Interaction ADMM Unfolding Network for Hyperspectral and Multispectral Image Fusion",
    "description": "SCIAU-Net uses dense Vision RWKV blocks in an unrolled ADMM network to fuse hyperspectral and multispectral features. On Pavia Center, removing this module reduced PSNR from 46.39 to 45.38 dB.",
    "date": "2026-02-06",
    "tags": "Image",
    "img": "images/papers-images/img-20260206-2.jpg",
    "link": "https://doi.org/10.1109/JSTARS.2026.3661580"
  },
  {
    title: "Surv-RWKV: Cross-modal receptance weighted key-value interaction with optimal transport feature alignment for survival analysis",
    description: "This paper proposes Surv-RWKV, applying the RWKV encoder to extract features from WSI and gene pathway sequences. It introduces an optimal transport feature alignment module to map features into a shared latent space, and uses RSF and CRDI modules to dynamically model cross-modal interactions, improving survival prediction accuracy.",
    date: "2026-02-04",
    tags: "Sequence",
    img: "images/papers-images/img-20260204-1.png",
    link: "https://www.sciencedirect.com/science/article/abs/pii/S0957417426004197"
  },
  {
    "title": "Asymptotic Semantic Collapse in Hierarchical Optimization",
    "description": "This paper, based on RWKV-7 13B GGUF checkpoint, conducts a dataset-free benchmark with zero hash collisions, reporting mean compliance of 0.50 under greedy decoding and 0.531 under stochastic decoding, with final Jaccard-to-anchor similarity values of 0.295 and 0.224 respectively. It studies asymptotic semantic collapse in multi-agent language systems, modeling semantic states on Riemannian manifolds and analyzing projection dynamics.",
    "date": "2026-02-01",
    "tags": "Language",
    "img": "images/papers-images/img-20260201-2.png",
    "link": "https://arxiv.org/abs/2602.18450"
  },
  {
    title: "KAN We Flow? Advancing Robotic Manipulation with 3D Flow Matching via KAN & RWKV",
    description: "This work replaces the UNet-style backbone of flow matching with an RWKV-KAN UNet. Utilizing RWKV for temporal/channel-wise task context propagation and GroupKAN spline-based feature calibration, it achieves an 86.8% parameter reduction, maintains fast inference, and attains optimal success rates in robotic manipulation.",
    date: "2026-02-01",
    tags: "3D/4D",
    img: "images/papers-images/img-20260201-1.png",
    link: "https://arxiv.org/abs/2602.01115"
  },
  {
    title: "SeisRWKV: Multi-scale Feature Interaction with Linear Complexity for Seismic Neighboring-shot Interference Mitigation",
    description: "This work proposes SeisRWKV, which constructs multi-scale feature interaction modules using RWKV layers with co-wkv bidirectional attention mechanism for global modeling at linear complexity. It integrates an MCF module to enhance cross-channel information integration and multi-scale feature fusion, precisely suppressing neighboring-shot interference in seismic data.",
    date: "2026-01-29",
    tags: "Sequence",
    img: "images/papers-images/img-20260129-1.png",
    link: "https://www.researchsquare.com/article/rs-8709232/v1"
  },
  {
    title: "U-RWKV: Accurate and Efficient Volumetric Medical Image Segmentation via RWKV",
    description: "This paper proposes a Tri-directional Spatial Enhancement RWKV (TSE-R) block for volumetric medical image segmentation. Utilizing RWKV for global modeling, it integrates spatial shift strategies with a tri-directional scanning mechanism, achieving 87.21% Dice score and reducing parameters by 16.08x while enhancing accuracy.",
    date: "2026-01-23",
    tags: "3D/4D",
    img: "images/papers-images/img-20260123-1.png",
    link: "https://ieeexplore.ieee.org/abstract/document/11360601"
  },
  {
    "title": "H-RWKV: Hybrid model architecture for RWKV",
    "description": "H-RWKV combines RWKV TimeMix with Transformer attention in a single language model. The authors train different mixtures on SlimPajama-6B and compare them with all-RWKV and all-Transformer models.",
    "date": "2026-01-20",
    "tags": "General",
    "img": "images/papers-images/img-20260120-1.jpg",
    "link": "https://doi.org/10.1145/3786709.3786721"
  },
  {
    title: "A Method for Detecting Spatio-temporal Correlation Anomalies of WSN Nodes Based on Topological Information Enhancement and Time-frequency Feature Extraction",
    description: "In the time-domain and frequency-domain feature extraction branches, a CFE module based on RWKV is embedded to process long-range dependency tasks through parallel training, reduce computational complexity, and fully extract temporal correlation features between different time modalities.",
    date: "2026-01-17",
    tags: "Sequence",
    img: "images/papers-images/img-20260117-1.png",
    link: "https://arxiv.org/abs/2601.11951"
  },
  {
    title: "ROSA-Tuning: Enhancing Long-Context Modeling via Suffix Matching",
    description: "Based on RWKV-8 ROSA, this work deploys it in parallel with the attention mechanism on the CPU to identify historical positions in long contexts relevant to the current query. Retrieved information is injected into the model state in a trainable manner, significantly restoring the long-context modeling capability of window attention models and achieving performance close to global attention.",
    date: "2026-01-14",
    tags: "General",
    img: "images/papers-images/img-20260114-1.png",
    link: "https://arxiv.org/abs/2602.02499"
  },
  {
    title: "Hi-RWKV: Hierarchical RWKV Modeling for Hyperspectral Image Classification",
    description: "Based on RWKV, Hi-RWKV embeds hierarchical blocks as core modules in each encoder stage. It achieves global spatial context modeling through bidirectional spatial propagation and edge-aware gating, introduces learnable band embeddings and channel mixing to enhance cross-band discriminability, and enables efficient pixel-level classification with linear complexity.",
    date: "2026-01-12",
    tags: "Image",
    img: "images/papers-images/img-20260112-1.png",
    link: "https://ieeexplore.ieee.org/document/11333959"
  },
  {
    title: "EmbeddingRWKV: State-Centric Retrieval with Reusable States",
    description: "Based on RWKV as a unified backbone for retrieval and reranking, this approach learns state representations to generate reusable states for offline caching. During reranking, only query tokens are processed, decoupling inference cost from document length and achieving 5.4×–44.8× speedup.",
    date: "2026-01-10",
    tags: "Language",
    img: "images/papers-images/img-20260110-1.png",
    link: "https://arxiv.org/abs/2601.07861"
  },
  {
    title: "DyRSRNet: A Lightweight Super-Resolution Framework Based on Dynamic Recursive State-Space Networks",
    description: "This paper introduces DyRSRNet, a lightweight super-resolution framework that embeds the DyRWKV mechanism within DyRWSSB blocks. These blocks serve as the core components of the VRSE module, effectively modeling cross-directional spatial dependencies and channel interactions to enhance texture detail restoration.",
    date: "2026-01-09",
    tags: "Image",
    img: "images/papers-images/img-20260109-1.png",
    link: "https://link.springer.com/chapter/10.1007/978-981-95-5702-8_4"
  },
  {
    title: "MFC-RFNet: A Multi-scale Guided Rectified Flow Network for Radar Sequence Prediction",
    description: "This paper, based on RWKV, proposes MFC-RFNet, a generative framework for radar-based precipitation nowcasting that integrates multi-scale communication with guided feature fusion. The model introduces three key modules: Feature Communication Module (FCM) for bidirectional cross-scale interaction, Condition-Guided Spatial Transform Fusion (CGSTF) for aligning shallow features, and Wavelet-Guided Skip Connection (WGSC) for preserving high-frequency components. Lightweight Vision-RWKV blocks are deployed at deep stages to capture long-range spatiotemporal dependencies efficiently. Evaluations on four datasets show consistent improvements over baselines, particularly at higher rain-rate thresholds and longer lead times.",
    date: "2026-01-07",
    tags: "Sequence",
    img: "images/papers-images/img-20260107-1.png",
    link: "https://arxiv.org/abs/2601.03633"
  },
  {
    title: "Graph fusion model for unimodal and multimodal fake news detection",
    description: "Based on RWKV, this study embeds the RWKV MLP-mixer into the text encoding module of the unimodal detection model CMGN, replacing traditional MLPs to capture long-range dependencies in news texts. This generates high-dimensional vectors for subsequent feature fusion, thereby improving detection accuracy.",
    date: "2026-01-07",
    tags: "Language",
    img: "images/papers-images/img-20260107-2.png",
    link: "https://rose-ibadai.repo.nii.ac.jp/records/2001365"
  },
  {
    title: "Natural Cognizing Video: A Decoupling and Integration Network for General Event Boundary Captioning",
    description: "This paper proposes a decoupling and integration network for general event boundary captioning. Utilizing RWKV layers in the event branch encoder to process video frame sequences for dynamic change modeling, it combines the parallel training advantages of Transformers with the efficient inference benefits of RNNs, thereby improving the accuracy of state description generation.",
    date: "2026-01-06",
    tags: "3D/4D",
    img: "images/papers-images/img-20260106-1.png",
    link: "https://ieeexplore.ieee.org/abstract/document/11329489"
  },
  {
    title: "Exploring Linear Attention in Underwater Image Enhancement with Retinex Theory",
    description: "This paper, based on RWKV, proposes Retinex-RWKV, a novel framework integrating Retinex theory with RWKV's linear attention for underwater image enhancement. The approach introduces an improved R-RWKV module with SS2D-WKV scanning for global context and Omni-token shift for local features, achieving superior color restoration and detail enhancement while maintaining computational efficiency.",
    date: "2026-01-05",
    tags: "Image",
    img: "images/papers-images/img-20260105-1.png",
    link: "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6023431"
  },
  {
    title: "HFRWKV: A High-Performance Fully On-Chip Hardware Accelerator for RWKV",
    description: "This paper proposes HFRWKV, an FPGA-based hardware accelerator specifically designed for RWKV models. It introduces a novel hardware-friendly hybrid-precision quantization strategy (Δ-PoT) and reusable architectures for complex operations, combined with a fully on-chip computing system. The design eliminates memory bottlenecks through computation reordering and chunked double buffering, achieving significant throughput and energy efficiency improvements over CPU and GPU baselines.",
    date: "2026-01-05",
    tags: "General",
    img: "images/papers-images/img-20260105-2.png",
    link: "https://arxiv.org/abs/2601.02135"
  },
  {
    "title": "Method of lightweight aero-engine RUL prediction based on RWKV",
    "description": "The authors compress RWKV with depthwise separable convolutions and low-rank decomposition to predict the remaining useful life of aircraft engines. On FD001, the models used 25%–40% fewer parameters than the Transformer baseline, with 8.0%–18.1% higher RMSE.",
    "date": "2026",
    "tags": "Sequence",
    "img": "images/papers-images/img-20260415-1.jpg",
    "link": "https://xddj.cbpt.cnki.net/portal/journal/portal/client/paper/5b9890bccb58860babff4755250b96b0"
  },
  {
    title: "IESS-FusionNet: Physiologically Inspired EEG-EMG Fusion with Linear Recurrent Attention for Infantile Epileptic Spasms Syndrome Detection",
    description: "This paper, based on RWKV architecture, proposes IESS-FusionNet for detecting Infantile Epileptic Spasms Syndrome using synchronized EEG-EMG signals. The framework features unimodal encoders with hierarchical feature extraction and a novel Cross Time-Mixing module that leverages RWKV's linear recurrent attention to model physiologically plausible, time-decaying cross-modal interactions. Evaluated on clinical data, it achieves 89.5% accuracy while reducing parameters by 60% compared to cross-attention, enabling efficient real-time deployment.",
    date: "2025-12-31",
    tags: "Sequence",
    img: "images/papers-images/img-20251231-1.png",
    link: "https://www.mdpi.com/2306-5354/13/1/57"
  },
  {
    "title": "A Multi-Scale Attention-Enhanced RWKV for Cross-Level Medical Image Segmentation",
    "description": "MARCS combines RWKV layers, convolutions, and cross-level attention to aggregate organ features at multiple spatial scales. The authors evaluate medical image segmentation on Synapse and ACDC.",
    "date": "2025-12-26",
    "tags": "Image",
    "img": "images/papers-images/img-20251226-1.jpg",
    "link": "https://doi.org/10.1109/aibdf67964.2025.11440735"
  },
  {
  title: "RWKV-SKF: A recurrent architecture with state-space and frequency-domain filtering for dissolved oxygen predicting and revealing influencing mechanisms",
  description: "Based on the RWKV architecture, this study proposes the RWKV-SKF framework. By integrating state-space Kalman filtering with frequency-domain Fourier filtering, it effectively handles sensor noise and periodic dynamics to enhance dissolved oxygen prediction accuracy. Experiments demonstrate the model's superior performance and its ability to reveal key influencing mechanisms.",
  date: "2025-12-24",
  tags: "Sequence",
  img: "images/papers-images/img-20251224-1.png",
  link: "https://www.sciencedirect.com/science/article/abs/pii/S0020025525011557"
  },
  {
  title: "DME-RWKV: An Interpretable Multimodal Deep Learning Framework for Predicting Anti-VEGF Response in Diabetic Macular Edema",
  description: "This study proposes the DME-RWKV model based on the RWKV architecture to predict anti-VEGF treatment response in patients with Diabetic Macular Edema (DME). Fusing OCT and ultra-widefield imaging with causal attention learning, the model performs excellently in biomarker segmentation and treatment response prediction, demonstrating high accuracy and interpretability.",
  date: "2025-12-21",
  tags: "Image",
  img: "images/papers-images/img-20251221-1.png",
  link: "https://www.mdpi.com/2306-5354/13/1/12"
  },
  {
    "title": "Dense-RWKV: A More Effective UNet for Medical Image Translation",
    "description": "Dense-RWKV connects RWKV blocks densely in a U-shaped network and uses high- and low-frequency information to guide synthesis across MRI modalities. The authors evaluate reconstruction quality on BraTS 2023.",
    "date": "2025-12-19",
    "tags": "Image",
    "img": "images/papers-images/img-20251219-1.jpg",
    "link": "https://doi.org/10.1109/icvrv67992.2025.00036"
  },
  {
    title: "LADY: Linear Attention for Autonomous Driving Efficiency without Transformers",
    description: "This paper, based on RWKV-7 modules, proposes LADY, the first fully linear attention-based end-to-end autonomous driving model. It introduces a lightweight linear cross-attention mechanism to enable efficient cross-modal fusion while maintaining linear complexity. LADY fuses multi-frame camera and LiDAR features with constant computational and memory overhead, enabling long-range temporal context integration. Experiments on NAVSIM and Bench2Drive benchmarks show state-of-the-art performance with significantly reduced computational cost, validated on edge devices.",
    date: "2025-12-17",
    tags: "3D/4D",
    img: "images/papers-images/img-20251217-1.png",
    link: "https://arxiv.org/abs/2512.15038"
  },
  {
    "title": "VRWKV-MSA: Multi-Modal Survival Analysis Using VRWKV with Optimal Transport Alignment",
    "description": "VRWKV-MSA encodes whole-slide pathology images with Vision RWKV for cancer survival prediction. It aligns image and genomic features using optimal transport, then fuses them with bidirectional decaying cross-attention.",
    "date": "2025-12-12",
    "tags": "Image",
    "img": "images/papers-images/img-20251212-1.jpg",
    "link": "https://doi.org/10.1109/bddm68348.2025.11442002"
  },
  {
    title: "SemanticBBV: A Semantic Signature for Cross-Program Knowledge Reuse in Microarchitecture Simulation",
    description: "This paper, based on RWKV, introduces SemanticBBV, a two-stage framework for generating semantic, performance-aware program signatures to enable cross-program knowledge reuse in microarchitecture simulation. It first uses a lightweight RWKV-based encoder to create Basic Block Embeddings (BBEs) capturing assembly semantics, then aggregates these with an order-invariant Set Transformer co-trained with triplet loss and CPI regression. This approach achieves 86.3% accuracy in cross-program performance estimation using just 14 universal points, yielding a 7143× simulation speedup.",
    date: "2025-12-11",
    tags: "Sequence",
    img: "images/papers-images/img-20251211-1.png",
    link: "https://arxiv.org/abs/2512.10231"
  },
  {
    title: "Fourier-RWKV: A Multi-State Perception Network for Efficient Image Dehazing",
    description: "This paper, based on RWKV, proposes Fourier-RWKV, a novel dehazing framework that integrates spatial, frequency-domain, and semantic perceptual states. It introduces DQ-Shift for adaptive spatial perception, extends WKV attention to the Fourier domain for global modeling, and employs SBM for encoder-decoder feature alignment. The model achieves state-of-the-art performance with linear complexity, effectively handling non-uniform haze while reducing computational overhead.",
    date: "2025-12-09",
    tags: "Image",
    img: "images/papers-images/img-20251209-2.png",
    link: "https://arxiv.org/abs/2512.08161"
  },
  {
    title: "FRWKV:Frequency-Domain Linear Attention for Long-Term Time Series Forecasting",
    description: "This paper, based on RWKV's linear attention mechanism, proposes FRWKV, a frequency-domain linear-attention framework for long-term time series forecasting. By integrating RWKV's O(T) linear attention with frequency-domain analysis, FRWKV overcomes the quadratic complexity of traditional Transformers while effectively exploiting spectral information. The model processes real and imaginary frequency components separately through RWKV-style state recursion, achieving scalable long-sequence modeling. Extensive experiments on eight datasets demonstrate state-of-the-art performance, with ablation studies confirming the synergy between linear attention and frequency-domain processing.",
    date: "2025-12-09",
    tags: "Sequence",
    img: "images/papers-images/img-20251209-1.png",
    link: "https://arxiv.org/abs/2512.07539"
  },
  {
    title: "EG-Net: Edge-Global aware network for accurate skin lesion segmentation",
    description: "This paper proposes EG-Net, a novel segmentation network for melanoma that integrates RWKV-based global modeling. The Edge-Global Aware Network combines an edge feature extraction module using HSV color space and gradient information with an RWKV-based global context module to enhance boundary precision and overall segmentation accuracy. Experiments on ISIC2016, HAM10000, and PH2 datasets demonstrate state-of-the-art performance, achieving Dice scores above 90% in cross-dataset validation, showcasing strong robustness and clinical potential.",
    date: "2025-12-01",
    tags: "Image",
    img: "images/papers-images/img-20251201-1.png",
    link: "https://www.sciencedirect.com/science/article/abs/pii/S1746809425018142"
  },
  {
    "title": "Bi-directionalization of Auto-regressive RWKV Model",
    "description": "The authors design eight bidirectional configurations of RWKV time mixing and channel mixing. They train encoders of comparable size from scratch and compare them on named entity recognition, phrase chunking, and Korean morphological and part-of-speech tagging.",
    "date": "2025-11-30",
    "tags": "Language",
    "img": "images/papers-images/img-20251130-1.jpg",
    "link": "https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE12548329"
  },
  {
    "title": "AFF-UNet-RWKV: A Medical Image Deblurring Network with Multi-scale Attention and Lightweight RWKV Modules",
    "description": "AFF-UNet-RWKV combines multiscale feature fusion with gated RWKV-lite 2D modules in a U-shaped network. The modules use large-kernel convolutions and axial pooling to aggregate spatial information. The authors evaluate deblurring on three MedMNIST tasks.",
    "date": "2025-11-21",
    "tags": "Image",
    "img": "images/papers-images/img-20251121-1.jpg",
    "link": "https://doi.org/10.1109/icicml67980.2025.11333678"
  },
  {
  title: "Robin: RWKV Accelerator using Block Circulant Matrices based on FPGA",
  description: "This paper introduces Robin, a hardware-software co-design FPGA accelerator for the RWKV model. To address storage and calculation bottlenecks, it proposes Partial Block Circulant Matrices (PBCM) at the algorithm level to compress weights while maintaining accuracy. At the hardware level, it designs configurable cyclic computation cores using DSP encapsulation. Experiments show Robin achieves up to 3.09x throughput and 7.31x energy efficiency improvements compared to the Tesla A100 GPU.",
  date: "2025-11-20",
  tags: "Language",
  img: "images/papers-images/img-20251120-3.png",
  link: "https://ieeexplore.ieee.org/document/11240845"
  },
  {
    title: "Evolution Strategies at the Hyperscale",
    description: "Applying its novel method to fine-tune RWKV-7 models, this paper introduces Evolution Guided General Optimization via Low-rank Learning (EGGROLL), an evolution strategies algorithm for backprop-free optimization of billion-parameter networks. EGGROLL overcomes the computational and memory bottlenecks of traditional ES by employing low-rank parameter perturbations, analogous to LoRA. This dramatically improves training throughput, enabling stable pre-training of novel recurrent architectures and outperforming gradient-based methods in reasoning tasks. The method's effectiveness is demonstrated across reinforcement learning, LLM fine-tuning, and pre-training from scratch with purely integer datatypes.",
    date: "2025-11-20",
    tags: "General",
    img: "images/papers-images/img-20251120-1.png",
    link: "https://www.arxiv.org/abs/2511.16652"
  },
  {
    title: "基于动态邻接融合与通道混合的图神经网络社团检测方法",
    description: "Inspired by the RWKV-style ChannelMix architecture, this paper proposes the Temporal-Channel Graph Attention Network (TC-GAT) for dynamic community detection. The model addresses limitations in existing dynamic graph methods by introducing two novel components: a Dynamic Adjacency Fusion (DAF) module to capture diverse temporal behaviors via node-adaptive weights, and a lightweight Graph Channel Mixer (GCM) to enhance node representations by modeling feature channel interactions. Experiments on real-world dynamic graph datasets demonstrate that TC-GAT significantly outperforms mainstream models in both accuracy and efficiency, effectively balancing performance and computational cost.",
    date: "2025-11-18",
    tags: "Sequence",
    img: "images/papers-images/img-20251118-1.png",
    link: "https://www.arocmag.cn/abs/2025.07.0271"
  },
  {
    title: "RawRWKV : An efﬁcient raw image enhancement framework via RWKV architecture",
    description: "This paper proposes RawRWKV, a novel framework based on the RWKV architecture for low-light raw image enhancement. Addressing the performance-efficiency trade-off in existing CNN and Vision Transformer methods, RawRWKV integrates RWKV blocks into a multi-scale U-Net structure. This design leverages linear attention to model global dependencies with low computational cost. Experiments on SID and MCR raw datasets show that the model achieves state-of-the-art performance in PSNR and SSIM metrics while maintaining low parameters and FLOPs, demonstrating RWKV's potential for efficient and effective image restoration.",
    date: "2025-11-17",
    tags: "Image",
    img: "images/papers-images/img-20251117-1.png",
    link: "https://link.springer.com/article/10.1007/s11760-025-04940-9"
  },
  {
    title: "ASALP: An Automatic Scaling Architecture for Edge Node Resources Based on Load Prediction",
    description: "This paper proposes ASALP, an automatic scaling architecture that enhances Kubernetes for edge computing using an improved RWKV-EFE model for proactive load prediction. To address the shortcomings of the default reactive autoscaler, ASALP integrates the RWKV-based predictor to forecast traffic and adjust resources in advance. This system, built on Kubernetes and KubeEdge, enables autonomous edge node scaling and dynamic load balancing. Experimental results demonstrate that this approach significantly improves request success rates and system stability compared to traditional methods, effectively mitigating issues caused by unstable network links in edge environments.",
    date: "2025-11-16",
    tags: "Sequence",
    img: "images/papers-images/img-20251116-1.png",
    link: "https://link.springer.com/chapter/10.1007/978-3-032-10466-3_32"
  },
  {
    title: "Otter: Mitigating Background Distractions of Wide-Angle Few-Shot Action Recognition with Enhanced RWKV",
    description: "This paper, based on an enhanced Receptance Weighted Key Value (RWKV) architecture, introduces Otter to address background distractions in wide-angle few-shot action recognition (FSAR). The proposed model features two key components: the Compound Segmentation Module (CSM), which highlights subjects by segmenting frames and learning patch weights, and the Temporal Reconstruction Module (TRM), which reconstructs degraded temporal relations using bidirectional scanning. Otter combines these modules to simultaneously emphasize subjects and improve temporal modeling, achieving state-of-the-art results on challenging wide-angle video benchmarks.",
    date: "2025-11-11",
    tags: "3D/4D",
    img: "images/papers-images/img-20251111-1.png",
    link: "https://arxiv.org/abs/2511.06741"
  },
  {
    title: "MRT: Learning Compact Representations with Mixed RWKV-Transformer for Extreme Image Compression",
    description: "This paper proposes a Mixed RWKV-Transformer (MRT) architecture for extreme image compression, addressing the spatial redundancy in conventional 2-D latent representations. The model encodes images into a more compact 1-D format by synergistically using RWKV modules to capture global dependencies across image windows and Transformer blocks for local details within them. A dedicated RWKV Compression Model (RCM) further enhances efficiency by compressing these 1-D features. Experiments show MRT achieves state-of-the-art rate-distortion performance, significantly outperforming existing methods at extremely low bitrates by reducing redundancy more effectively.",
    date: "2025-11-10",
    tags: "Image",
    img: "images/papers-images/img-20251110-1.png",
    link: "https://arxiv.org/abs/2511.06717"
  },
  {
    title: "RWKVSR: Receptance Weighted Key-Value Network for Hyperspectral Image Super-Resolution",
    description: "This paper, based on RWKV architecture, proposes RWKVSR for hyperspectral image super-resolution, addressing computational inefficiencies and spectral-spatial fusion challenges. The method integrates a linear-complexity RWKV module for global dependency modeling, a Spectral-Spatial Residual Module with anisotropic 3D convolutions for multi-scale feature extraction, and a Hyperspectral Frequency Loss for spectral consistency. Experiments on CAVE and Harvard datasets demonstrate state-of-the-art performance in balancing accuracy and efficiency.",
    date: "2025-10-30",
    tags: "Image",
    img: "images/papers-images/img-20251030-2.png",
    link: "https://ieeexplore.ieee.org/document/11222729"
  },
  {
    title: "SleepRWKVNet: A multimodal sleep staging network integrating bidirectional interactive RWKV and physiological prior-driven sequence-aware loss",
    description: "This paper proposes SleepRWKVNet, a novel multimodal sleep staging network built upon a bidirectional interactive RWKV module (Bi-IFM). It addresses inconsistent modality contributions and inefficient long-sequence modeling by effectively fusing features from EEG, EOG, and EMG signals. The network also introduces a physiological prior-driven sequence-aware loss (PS-Loss), which incorporates subject-specific Markov transition probabilities to mitigate class imbalance and improve modeling of sleep stage transitions. Experiments on three public datasets demonstrate superior performance over existing methods, offering a robust solution for accurate automated sleep staging.",
    date: "2025-10-30",
    tags: "Sequence",
    img: "images/papers-images/img-20251030-1.png",
    link: "https://www.sciencedirect.com/science/article/abs/pii/S1746809425012248"
  },
  {
    title: "WKV-sharing embraced random shuffle RWKV high-order modeling for pan-sharpening",
    description: "This paper, based on the RWKV architecture, proposes a novel model for image pan-sharpening. It introduces a Random Shuffle scanning strategy to eliminate biases from fixed-sequence scanning in the spatial mixer. The model also incorporates a WKV-sharing mechanism to transfer activations across layers, reducing latency and enabling high-order interactions in the channel mixer. A random weight manifold loss is used to regularize the optimization space. This approach, named RS-RWKV, is shown to outperform state-of-the-art methods on pan-sharpening benchmarks, demonstrating superior multi-modal synergy and efficiency.",
    date: "2025-10-29",
    tags: "Image",
    img: "images/papers-images/img-20251029-1.png",
    link: "https://openreview.net/forum?id=gqfQfqDQhx"
  },
  {
    title: "Freq-RWKV: Granularity-Aware Spatial-Frequency Synergy via Dual-Domain Recurrent Scanning for Pan-sharpening",
    description: "This paper introduces Freq-RWKV, a novel spatial-frequency adaptive RWKV framework designed for pan-sharpening. To address the challenge of reconstructing high-frequency details, it proposes a dual-domain scanning mechanism guided by wavelet analysis within a U-shaped, coarse-to-fine fusion network. The architecture uses specialized modules to coordinate granularity-aware scanning across spatial and frequency domains, enabling the model to effectively improve the spatial resolution of multispectral images by integrating textural information from corresponding panchromatic images. Experimental results on multiple satellite datasets validate the method's superior performance.",
    date: "2025-10-27",
    tags: "Image",
    img: "images/papers-images/img-20251027-1.png",
    link: "https://dl.acm.org/doi/abs/10.1145/3746027.3755521"
  },
  {
    title: "Learning Structural Priors via Laplacian RWKV Diffusion with Light-Effect Dataset for Nighttime Visibility Enhancement",
    description: "This paper, based on the RWKV architecture, addresses joint nighttime visibility enhancement by tackling both low-light conditions and light-effect suppression. It introduces a new paired dataset, NightLight, for supervised training. The proposed method is a two-stage diffusion model that utilizes a novel Dual-Loop Laplacian RWKV (Lap-RWKV) to extract structural priors from the image. These priors guide the diffusion process to accurately remove light artifacts and enhance dark regions, outperforming state-of-the-art methods in joint light-effect suppression and low-light image enhancement tasks.",
    date: "2025-10-27",
    tags: "Image",
    img: "images/papers-images/img-20251027-2.png",
    link: "https://dl.acm.org/doi/abs/10.1145/3746027.3755510"
  },
  {
    title: "RWKV-PCSSC: Exploring RWKV Model for Point Cloud Semantic Scene Completion",
    description: "This paper proposes RWKV-PCSSC, a lightweight network for point cloud semantic scene completion inspired by the Receptance Weighted Key Value (RWKV) mechanism. To address the high complexity of existing methods, it introduces an RWKV Seed Generator (RWKV-SG) to produce a coarse scene representation and RWKV Point Deconvolution (RWKV-PD) modules for progressive refinement. This novel architecture significantly reduces model parameters and memory usage while achieving state-of-the-art performance on various indoor and outdoor datasets, demonstrating an efficient approach to generating complete semantic scenes from partial point cloud inputs.",
    date: "2025-10-27",
    tags: "3D/4D",
    img: "images/papers-images/img-20251027-3.png",
    link: "https://dl.acm.org/doi/abs/10.1145/3746027.3754908"
  },
  {
    title: "RWKV3D: An RWKV-Based Model with Multiple Training Strategies for Point Cloud Analysis",
    description: "This paper introduces RWKV3D, a novel computational framework based on the RWKV architecture, specifically tailored for point cloud analysis. To adapt RWKV for unordered 3D data, the model replaces the standard MLP layer with a Local Feature Mixer (LFM) for enhanced fine-grained feature extraction and introduces a Bidirectional Multi-head Shift (BMS) mechanism to expand the receptive field. The framework is adaptable to multiple training strategies, and experimental results show that RWKV3D outperforms Transformer and Mamba-based methods on benchmarks like ModelNet40 and ScanObjectNN while maintaining lower computational costs.",
    date: "2025-10-27",
    tags: "3D/4D",
    img: "images/papers-images/img-20251027-4.png",
    link: "https://dl.acm.org/doi/abs/10.1145/3746027.3755658"
  },
  {
    "title": "Dil-RWKV: A Hybrid Framework for Automated AIF Selection and Enhanced Hemodynamic Quantification in Dynamic Contrast - Enhanced Medical Imaging",
    "description": "Dil-RWKV combines dilated convolutions with RWKV temporal modeling to select arterial input functions from dynamic contrast-enhanced MRI. The authors evaluate the selections using multi-institutional data and expert cerebral blood volume maps.",
    "date": "2025-10-24",
    "tags": "Sequence",
    "img": "images/papers-images/img-20251024-1.jpg",
    "link": "https://doi.org/10.1109/icsps66615.2025.11347848"
  },
  {
    title: "RS³-RWKV: Leveraging RWKV for Efficient Remote Sensing Semantic Segmentation",
    description: "This paper introduces RS3-RWKV, a novel framework based on the RWKV architecture for efficient semantic segmentation of high-resolution remote sensing images. To address challenges like multi-scale targets and complex spatial dependencies, the authors propose a proximity-sensitive WKV attention mechanism (PS-WKV) with a spiral scan and a scale-adaptive shift mechanism (SA-Shift). These innovations enhance the model's ability to capture global context and adapt to varying object sizes. Experiments on the LoveDA and ISPRS Potsdam datasets show that RS3-RWKV achieves a superior balance of accuracy and computational efficiency compared to CNN, Transformer, and Mamba models.",
    date: "2025-10-22",
    tags: "Image",
    img: "images/papers-images/img-20251022-1.png",
    link: "https://ieeexplore.ieee.org/abstract/document/11214221"
  },
  {
    "title": "μRWKV: A Memory-Efficient Model for Time-Series Prediction of Greenhouse Temperature and Energy Loads",
    "description": "μRWKV adapts RWKV's input projection and regression head for greenhouse temperature and energy load forecasting under memory constraints. The authors compare it with tuned LSTM and GRU models using measurements collected in winter.",
    "date": "2025-10-14",
    "tags": "Sequence",
    "img": "images/papers-images/img-20251014-1.jpg",
    "link": "https://doi.org/10.1109/iecon58223.2025.11221899"
  },
  {
    title: "FS-RWKV: Leveraging Frequency Spatial-Aware RWKV for 3T-to-7T MRI Translation",
    description: "This paper introduces FS-RWKV, an RWKV-based framework for synthesizing high-quality 7T MRI images from more accessible 3T scans. The model features two novel components: a Frequency Spatial Omnidirectional-Shift (FSO-Shift) module that uses wavelet decomposition to enhance global context while preserving high-frequency details, and a Structural Fidelity Enhancement Block (SFEB) for adaptive feature fusion. Comprehensive experiments show that FS-RWKV outperforms existing CNN, Transformer, GAN, and RWKV-based methods in 3T-to-7T translation, achieving superior anatomical fidelity and perceptual quality on medical imaging datasets.",
    date: "2025-10-10",
    tags: "Image",
    img: "images/papers-images/img-20251010-1.png",
    link: "https://arxiv.org/abs/2510.08951"
  },
  {
    title: "Bridging Transformers and RWKV: Towards Efficient Multimodal Video Understanding",
    description: "This paper proposes a hybrid RWKV-Transformer architecture to address the prohibitive computational cost of processing long videos in Multimodal Large Language Models (MLLMs). It replaces some Transformer layers with efficient RWKV modules, initializing their weights from pre-trained attention projections and using a progressive distillation strategy. To combat RWKV's history decay, cross-attention with global scene tokens is incorporated. This hybrid model significantly boosts throughput—by 20% when replacing 25% of layers—while matching or exceeding the performance of the original Transformer on multiple video understanding benchmarks.",
    date: "2025-10-08",
    tags: "3D/4D",
    img: "images/papers-images/img-20251008-1.png",
    link: "https://openreview.net/forum?id=kmNqnwA4aV"
  },
  {
    title: "DREAMSTATE: Diffusing States and Parameters for Recurrent Large Language Models",
    description: "This paper, based on the RWKV architecture, investigates the model's internal state as an editable knowledge representation. It introduces the DREAMSTATE framework, which uses a conditional Diffusion Transformer to model and generate RWKV states for controlled inference. Addressing the limitations of static recurrence, the authors propose a novel hybrid architecture where a diffusion model dynamically synthesizes the core WKV parameters based on global context. Experiments validate that the RWKV state is a structured manifold and confirm the training stability of this dynamic, context-aware design, opening new avenues for controllable generative models.",
    date: "2025-10-08",
    tags: "Language",
    img: "images/papers-images/img-20251008-2.png",
    link: "https://openreview.net/forum?id=HHsD970kdE"
  },
  {
    title: "GDSR: Global-Detail Integration through Dual-Branch Network with Wavelet Losses for Remote Sensing Image Super-Resolution",
    description: "Introducing the Receptance Weighted Key Value (RWKV) model to remote sensing image super-resolution, this paper proposes GDSR, a dual-branch network designed to capture both global and local features simultaneously. One branch leverages RWKV to model long-range dependencies with linear complexity, while a parallel convolutional branch extracts fine details. A Global-Detail Reconstruction Module fuses these features, and a novel Dual-Group Multi-Scale Wavelet Loss enhances reconstruction fidelity. The proposed method outperforms state-of-the-art models in performance and computational efficiency on several remote sensing benchmarks.",
    date: "2025-10-06",
    tags: "Image",
    img: "images/papers-images/img-20251006-1.png",
    link: "https://ieeexplore.ieee.org/document/11192566"
  },
  {
    title: "Pretrained Bi-RWKV Model",
    description: "Based on the RWKV architecture, the Bi-RWKV model replaces the unidirectional Time Mixing module with a bidirectional version to enable bidirectional context modeling. It processes forward and backward paths in parallel, merges outputs through addition to enhance performance on natural language understanding tasks, maintains linear time complexity, and achieves a 1.95× inference speed improvement compared to Transformer models.",
    date: "2025-10-01",
    tags: "Language",
    img: "images/papers-images/img-20251001-1.png",
    link: "https://koreascience.kr/article/CFKO202533772024748.page"
  },
  {
    title: "VRWKV-Editor: Reducing quadratic complexity in transformer-based video editing",
    description: "This paper introduces VRWKV-Editor, a novel video editing framework based on the RWKV architecture designed to overcome the quadratic computational complexity of traditional attention mechanisms. By integrating a linear spatio-temporal aggregation module from VRWKV into a video diffusion model, the proposed method significantly reduces computational and memory costs. Experiments demonstrate that VRWKV-Editor achieves up to a 3.7x speedup and 60% lower memory usage compared to state-of-the-art methods. This efficiency is gained without sacrificing performance, maintaining competitive frame consistency and text alignment, especially for long, high-resolution videos.",
    date: "2025-09-30",
    tags: "3D/4D",
    img: "images/papers-images/img-20250930-1.png",
    link: "https://arxiv.org/abs/2509.25998v2"
  },
  {
    title: "C3-OWD: A Curriculum Cross-modal Contrastive Learning Framework for Open-World Detection",
    description: "Leveraging RWKV for efficient multimodal fusion, this paper proposes C3-OWD, a framework to address the trade-off between robustness in adverse conditions and generalization to unseen categories in object detection. It uses a two-stage curriculum learning approach: Stage 1 pre-trains on visible-infrared (RGBT) data for robustness, while Stage 2 performs vision-language alignment for open-vocabulary capabilities. An Exponential Moving Average (EMA) mechanism is introduced to prevent catastrophic forgetting between stages. The model demonstrates competitive performance on both robustness (FLIR) and open-world detection (OV-COCO, OV-LVIS) benchmarks.",
    date: "2025-09-27",
    tags: "Image",
    img: "images/papers-images/img-20250927-1.png",
    link: "https://arxiv.org/abs/2509.23316"
  },
  {
    title: "DPC-QA Net: A No-Reference Dual-Stream Perceptual and Cellular Quality Assessment Network for Histopathology Images",
    description: "This paper introduces DPC-QA Net, a dual-stream network for no-reference quality assessment of histopathology images, which utilizes an Aggr-RWKV module to aggregate cellular-level embeddings. The model combines a global perceptual stream using wavelet features with a cellular quality stream assessing nuclear and membrane fidelity. Fusing these streams via cross-attention, the network accurately detects staining, membrane, and nuclear issues, achieving high performance on pathology and general image quality datasets. The model’s quality scores strongly correlate with the success of downstream cell recognition tasks, enabling practical pre-screening for computational pathology.",
    date: "2025-09-19",
    tags: "Image",
    img: "images/papers-images/img-20250919-1.png",
    link: "https://arxiv.org/abs/2509.15802"
  },
  {
    title: "Mastering Air Combat through Model-Based Reinforcement Learning",
    description: "Based on an RWKV-style linear attention module in its world model, this paper introduces a model-based reinforcement learning agent for Within-Visual-Range air combat. The agent enhances the Dreamer framework with safety-aware objectives, contrastive predictive coding for long-range dependencies, and Dyna-style actor-critic updates. Trained through a population-based self-play pipeline with curriculum initialization, the agent achieves superior zero-shot performance, higher sample efficiency than model-free baselines, and rapid adaptation against novel opponents in a high-fidelity simulation, demonstrating a viable approach for deployable autonomous combat systems.",
    date: "2025-09-17",
    tags: "Sequence",
    img: "images/papers-images/img-20250917-1.png",
    link: "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5499593"
  },
  {
    "title": "EndoNet: Content-Aware Linear Attention for Endoscopic Video Super-Resolution",
    "description": "EndoNet uses content-aware RWKV to aggregate spatial and temporal information for endoscopic video super-resolution. The authors train and evaluate it on synthetic endoscopic videos and compare it with convolutional networks and Transformers.",
    "date": "2025-09-16",
    "tags": "3D/4D",
    "img": "images/papers-images/img-20250916-1.jpg",
    "link": "https://openreview.net/forum?id=si22iakiB5"
  },
  {
    title: "RWKV-VIO: An Efficient and Low-Drift Visual–Inertial Odometry Using an End-to-End Deep Network",
    description: "This paper introduces RWKV-VIO, a novel Visual–Inertial Odometry (VIO) framework based on the RWKV architecture. It addresses challenges in existing deep learning VIO methods, such as temporal modeling and computational efficiency, by leveraging RWKV's lightweight structure and linear computational complexity. The framework also integrates a new Res-Encoder and a parallel encoding strategy for IMU data to enhance feature extraction. Experimental results demonstrate that RWKV-VIO achieves competitive localization accuracy while significantly reducing model size and inference time compared to state-of-the-art approaches.",
    date: "2025-09-15",
    tags: "3D/4D",
    img: "images/papers-images/img-20250915-1.png",
    link: "https://www.mdpi.com/1424-8220/25/18/5737"
  },
  {
    title: "Enhanced Traffic Sign Recognition via RWKV with Deformable Attention",
    description: "This paper proposes a novel vision encoder, RWKV with Deformable Attention (RWKV-DA), to improve traffic sign recognition. The architecture integrates the linear computational efficiency of RWKV with the adaptive focus of deformable attention, enabling it to handle diverse input features and image deformations effectively. Tested on the German Traffic Sign Recognition Benchmark (GTSRB), the model achieves state-of-the-art accuracy and shows superior computational efficiency, outperforming Vision Transformers by up to 12 times on high-resolution images, making it suitable for real-time autonomous systems.",
    date: "2025-09-15",
    tags: "Image",
    img: "images/papers-images/img-20250915-2.png",
    link: "https://dl.acm.org/doi/10.1145/3757749.3757779"
  },
  {
    title: "Multi-modal dynamic brain graph representation learning for brain disorder diagnosis via temporal sequence model",
    description: "Inspired by the RWKV large language model architecture, this paper proposes an efficient temporal multi-modal graph neural network (ET_MGNN) for diagnosing brain disorders. The model integrates dynamic functional connectivity (DFC) and structural connectivity (SC) into a unified brain network representation. By leveraging an RWKV block to capture complex short- and long-term temporal dependencies in dynamic brain graph sequences, ET_MGNN demonstrates significantly improved classification accuracy for conditions like autism and Alzheimer's disease across three datasets, outperforming several strong baselines.",
    date: "2025-09-13",
    tags: "Image",
    img: "images/papers-images/img-20250913-2.png",
    link: "https://www.sciencedirect.com/science/article/abs/pii/S0925231225021812"
  },
  {
    title: "A Traditional Approach to Symbolic Piano Continuation",
    description: "This paper, based on the RWKV-7 architecture, proposes a simple yet effective method for symbolic piano music continuation. Contesting the trend of large foundation models, the authors train a small, 20-million-parameter RWKV model on the Aria-MIDI dataset using a standard next-token prediction objective. Results from the MIREX 2025 challenge show their specialized model performed on par with a much larger Transformer baseline. The work demonstrates that smaller, task-specific models remain highly competitive for constrained generative music tasks when built on strong fundamentals like quality data and an efficient architecture.",
    date: "2025-09-13",
    tags: "Audio",
    img: "images/papers-images/img-20250913-1.png",
    link: "https://arxiv.org/abs/2509.12267"
  },
  {
    title: "ITC-RWKV: Interactive Tissue–Cell Modeling with Recurrent Key-Value Aggregation for Histopathological Subtyping",
    description: "This paper introduces ITC-RWKV, an approach that adapts the Receptance Weighted Key-Value (RWKV) architecture for efficient cell-level feature aggregation in histopathological image analysis. ITC-RWKV proposes a novel dual-stream framework to address limitations of existing models in fine-grained tasks like cancer subtype classification. It combines a macroscale tissue feature pathway with a dedicated cell pathway featuring an Aggr-RWKV module for linear-complexity aggregation of cellular representations. A bidirectional tissue-cell interaction module further refines cross-scale information. The method outperforms state-of-the-art models on four benchmarks, demonstrating the critical role of its RWKV-based aggregation and tissue-cell interaction for accurate computational pathology.",
    date: "2025-09-12",
    tags: "Image",
    img: "images/papers-images/img-20250912-1.png",
    link: "https://research.manchester.ac.uk/en/publications/itc-rwkv-interactive-tissuecell-modeling-with-recurrent-key-value"
  },
    {
    title: "EfficientIML: Efficient High-Resolution Image Manipulation Localization",
    description: "This paper proposes EfficientIML, an efficient framework for high-resolution image manipulation localization, addressing challenges posed by emerging diffusion-based forgeries and computational constraints. It introduces SIF, the first ultra-high-resolution semantic inpainting forgery dataset (1200+ images > 1024x1024). The core of EfficientIML is a lightweight, three-stage EfficientRWKV backbone, a hybrid state-space and attention network derived from Vision-RWKV, which captures global context and local details with linear computational complexity. Coupled with a multi-scale supervision strategy, EfficientIML significantly outperforms state-of-the-art baselines in localization performance, FLOPs, and inference speed.",
    date: "2025-09-10",
    tags: "Image",
    img: "images/papers-images/img-20250910-1.png",
    link: "https://arxiv.org/abs/2509.08583"
  },
  {
    title: "Robotic control optimization based on receptance-weighted reinforcement learning",
    description: "This paper proposes applying an improved Recurrent Weighted Kernel Value (RWKV) neural network architecture to reinforcement learning (RL) for robotic control. The authors optimize RWKV's channel mixing module and use the modified architecture to replace the self-attention mechanism in the Decision Transformer model. By treating robotic control as a sequence modeling task, this approach leverages RWKV's efficiency. Experiments on D4RL datasets show the proposed RL RWKV model achieves higher accuracy and faster performance compared to the Decision Transformer, demonstrating its potential for low-latency, real-world robotic applications.",
    date: "2025-09-08",
    tags: "Sequence",
    img: "images/papers-images/img-20250908-1.png",
    link: "https://www.spiedigitallibrary.org/conference-proceedings-of-spie/13801/138011N/Robotic-control-optimization-based-on-receptance-weighted-reinforcement-learning/10.1117/12.3076952.short"
  },
  {
    title: "Spectral Channel Mixing Transformer with Spectral-Center Attention for Hyperspectral Image Classification",
    description: "This paper proposes TC-Former, a novel framework for hyperspectral image (HSI) classification that integrates RWKV linear attention with Transformer architecture to address high computational complexity in long sequence tasks. The TC-Former combines TimeMixFormer and HyperMixFormer modules. TimeMixFormer optimizes processing efficiency for long sequences using time decay weights, while HyperMixFormer enhances cross-channel interaction with a gated WKV mechanism. This innovative integration significantly improves HSI classification accuracy and reduces computational complexity, outperforming state-of-the-art algorithms on public datasets.",
    date: "2025-09-05",
    tags: "Image",
    img: "images/papers-images/img-20250905-1.png",
    link: "https://www.mdpi.com/2072-4292/17/17/3100"
  },
  {
    title: "AudioRWKV: Efficient and Stable Bidirectional RWKV for Audio Pattern Recognition",
    description: "This paper, based on RWKV7, proposes AudioRWKV (A-RWKV), an efficient and stable architecture for audio modeling. It addresses the O(L2) complexity of Transformers and the instability of Mamba models for long audio sequences. A-RWKV inherits RWKV7's recurrent formulation, replacing its 1D token-shift with a 2D depthwise separable convolution to capture local spectro-temporal patterns. Furthermore, it introduces a bidirectional WKV (Bi-WKV) kernel for global context modeling with linear complexity. Experiments show A-RWKV achieves performance parity with larger models while offering superior stability and speedup for long-form audio.",
    date: "2025-09-02",
    tags: "Audio",
    img: "images/papers-images/img-20250902-1.png",
    link: "https://arxiv.org/abs/2509.02167"
  },
  {
    title: "Hybrid CNN-RWKV with high-frequency enhancement for real-world chinese-english scene text image super-resolution",
    description: "This paper proposes a Hybrid CNN-RWKV with High-Frequency Enhancement (HCR-HFE) model for real-world Scene Text Image Super-Resolution (STISR). Leveraging the RWKV architecture's capability for long-distance modeling with linear computational complexity, HCR-HFE addresses the limitations of existing methods on complex Chinese characters. The model integrates a recurrent bidirectional WKV attention to establish 2D image dependencies, a high-frequency enhancement module, a multi-scale large kernel convolutional block, and multi-frequency channel attention. Extensive experiments on the Real-CE dataset demonstrate HCR-HFE's superior performance in text legibility, image fidelity, and perceptual quality, also showing broad applicability to general SR tasks.",
    date: "2025-08-30",
    tags: "Image",
    img: "images/papers-images/img-20250830-1.png",
    link: "https://link.springer.com/article/10.1007/s10489-025-06785-8"
  },
  {
    title: "Finch-LIC: Learned Image Compression with Gated Multihead Linear Attention",
    description: "This paper introduces FinchLIC, a novel linear attention-based learned image compression architecture that builds upon RWKV-like mechanisms. It proposes Multihead Bi-RWKV blocks to enhance feature extraction by expanding the scale of internal states, analogous to multi-head attention. Furthermore, a K-Manhattan distance token shift (KMshift) method is introduced to effectively model neighboring context and expand the receptive field. FinchLIC achieves competitive rate-distortion performance while maintaining linear computational complexity and lower GPU memory usage, demonstrating efficiency and effectiveness for high-resolution image compression.",
    date: "2025-08-28",
    tags: "Image",
    img: "images/papers-images/img-20250828-3.png",
    link: "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5413219"
  },
  {
    title: "DSM-Seg: A CNN-RWKV Hybrid Framework for Forward-Looking Sonar Image Segmentation in Deep-Sea Mining",
    description: "This paper introduces DSM-Seg, a novel CNN-RWKV hybrid framework for semantic segmentation of forward-looking sonar (FLS) images in deep-sea mining. Addressing challenges like noise and blurred boundaries, DSM-Seg integrates a Physical Prior-Based Semantic Guidance Module (PSGM) leveraging sonar-specific priors for boundary enhancement. Additionally, an RWKV-Based Global Fusion with Semantic Constraints (RGFSC) module is introduced to manage long-range dependencies and fuse local/global semantic information. Experiments on deep-sea terrain and marine debris datasets demonstrate significant improvements in segmentation accuracy and real-time performance, crucial for deep-sea mining vehicles.",
    date: "2025-08-28",
    tags: "Image",
    img: "images/papers-images/img-20250828-2.png",
    link: "https://www.mdpi.com/2072-4292/17/17/2997"
  },
  {
    title: "PointDGRWKV: Generalizing RWKV-like Architecture to Unseen Domains for Point Cloud Classification",
    description: "This paper introduces PointDGRWKV, the first RWKV-based framework specifically designed for Domain Generalization in Point Cloud Classification (DG PCC). It addresses challenges of applying RWKV to unstructured point clouds, such as spatial distortions from fixed token shifts and attention drift from exponential weighting. The proposed PointDGRWKV incorporates Adaptive Geometric Token Shift (AGT-Shift) for improved local geometric modeling and Cross-Domain Key Feature Distribution Alignment (CD-KDA) to enhance cross-domain robustness. Experiments demonstrate state-of-the-art performance on DG PCC benchmarks while maintaining RWKV's linear efficiency.",
    date: "2025-08-28",
    tags: "3D/4D",
    img: "images/papers-images/img-20250828-1.png",
    link: "https://arxiv.org/abs/2508.20835"
  },
  {
    title: "VAFTrack: asynchronous feature fusion via visual receptive weighted key-value perceptual for visual tracking",
    description: "This paper, based on the Receptance Weighted Key-Value (RWKV) model, introduces VAFTrack, an Asynchronous Fusion Tracking Model for Visual Object Tracking. It addresses challenges of insufficient feature fusion and redundancy by proposing a Visual Receptive Weighted Key-Value Perceptual Fusion Module (VPFM). VPFM integrates Contextual Spatial and Channel Perception Modules, employing a bidirectional attention mechanism and Quad-Directional Token Shift, alongside Spatial and Channel Optimization Enhancement Modules. VAFTrack achieves state-of-the-art results, enhancing tracking accuracy and robustness on datasets like TrackingNet, LaSOT, and GOT-10k by improving target awareness and adaptability to scene variations.",
    date: "2025-08-21",
    tags: "Image",
    img: "images/papers-images/img-20250821-1.png",
    link: "https://link.springer.com/article/10.1007/s00530-025-01913-3"
  },
  {
    title: "REB-former: RWKV-enhanced E-branchformer for Speech Recognition",
    description: "This paper introduces REB-former, an RWKV-enhanced E-Branchformer, to address the quadratic complexity of Transformer-based ASR models. It interleaves E-Branchformer and RWKV layers, proposing the GroupBiRWKV module to enable efficient bidirectional contextual feature capture and overcome RWKV's inherent unidirectional limitation. The model also incorporates an RWKVDecoder to further enhance temporal modeling. Experimental results demonstrate that REB-former achieves state-of-the-art performance on the LibriSpeech 100h dataset, with improved computational efficiency and a significant reduction in word error rate.",
    date: "2025-08-17",
    tags: "Audio",
    img: "images/papers-images/img-20250817-1.png",
    link: "https://www.isca-archive.org/interspeech_2025/song25b_interspeech.html"
  },
  {
    title: "A Multimodal Bone Stick Matching Approach Based on Large-Scale Pre-Trained Models and Dynamic Cross-Modal Feature Fusion",
    description: "This paper, based on RWKV-derived models (Vision-RWKV for images and RWKV for inscriptions), proposes a multimodal method for matching fragmented bone sticks. It integrates image, inscription, and archeological metadata using pre-trained models (Vision-RWKV, RWKV, BERT) and a dynamic cross-modal feature fusion mechanism. The approach achieves 94.73% matching accuracy at Rank-15 by effectively handling fractures, corrosion, and missing sections, outperforming traditional methods.",
    date: "2025-08-05",
    tags: "Image",
    img: "images/papers-images/img-20250805-1.png",
    link: "https://www.mdpi.com/2076-3417/15/15/8681"
  },
  {
    "title": "Lightweight Dual-Encoder UNeXt for Remote Sensing Image Segmentation",
    "description": "A dual encoder pairs RWKV-SAM with UNeXt and fuses their features for pixel-level segmentation of remote sensing imagery. The authors evaluate the model on Vaihingen and LoveDA.",
    "date": "2025-08-03",
    "tags": "Image",
    "img": "images/papers-images/img-20250803-1.jpg",
    "link": "https://doi.org/10.1109/igarss55030.2025.11243424"
  },
  {
    "title": "HRRS-VRWKV: A Novel Method for High-Resolution Remote Sensing Image Semantic Segmentation",
    "description": "HRRS-VRWKV combines bidirectional Vision RWKV with multiscale texture features to segment land cover in high-resolution remote sensing images. The authors evaluate accuracy and computational efficiency on LoveDA.",
    "date": "2025-08-03",
    "tags": "Image",
    "img": "images/papers-images/img-20250803-2.jpg",
    "link": "https://doi.org/10.1109/igarss55030.2025.11243309"
  },
  {
    title: "Monthly Service Prediction for 4G/5G Systems: A Short Time Series Based Neural Network Solution",
    description: "This paper, leveraging RWKV in its encoder, proposes a framework for monthly service prediction in 4G/5G networks. It introduces deep temporal clustering representation (DTCR) using RWKV-based encoding to cluster short time series data, followed by a decreasing time-difference network (DTD-Net) that crops input features block-wise to prevent overfitting. The solution achieves low prediction errors on real-world mobile network data, addressing challenges of limited data length and chaotic internal logic.",
    date: "2025-07-30",
    tags: "Sequence",
    img: "images/papers-images/img-20250730-1.png",
    link: "https://ieeexplore.ieee.org/abstract/document/11104274"
  },
  {
    title: "RWKV-Receptance Recurrent Key Value in the field of Speaker Diarization",
    description: "This paper, based on RWKV, introduces a novel approach to speaker diarization by integrating the RWKV architecture with End-to-End Neural Diarization (EEND). RWKV combines recurrent and transformer-like components to enable linear-time processing and memory efficiency. By replacing attention modules in EEND with RWKV-based time-mixing and channel-mixing blocks, the proposed RWKV-EEND framework efficiently handles long audio contexts. Evaluations show reduced diarization error rates and faster inference, making it suitable for real-time and low-resource audio systems.",
    date: "2025-07-29",
    tags: "Audio",
    img: "images/papers-images/img-20250729-1.png",
    link: "https://openreview.net/forum?id=5WG3x1hgdN"
  },
  {
    title: "SpikeRWKV:Energy-efficient Large Language Model with Spiking Neural Network",
    description: "This paper introduces SpikeRWKV, an energy-efficient language model based on the RWKV architecture that integrates Spiking Neural Networks (SNNs). To address the performance and energy trade-offs in traditional SNNs, the authors propose a novel Multi-head Spike Encoding scheme. This method enables parallel processing and hierarchical decomposition of spikes to enhance computational efficiency and fidelity. Experiments show SpikeRWKV significantly reduces energy consumption compared to the non-spiking RWKV model while achieving superior performance on natural language understanding tasks, including lower perplexity and improved bits-per-character scores.",
    date: "2025-07-27",
    tags: "Language",
    img: "images/papers-images/img-20250727-1.png",
    link: "http://poster-openaccess.com/files/ICIC2025/4202.pdf"
  },
  {
    title: "LowKeyEMG: Electromyographic typing with a reduced keyset",
    description: "This paper leverages the RWKV recurrent transformer language model to develop LowKeyEMG, a real-time interface enabling efficient text entry via surface electromyography (sEMG) with only 7 gesture keys. The system reduces the alphabet to 4 keys plus controls, using RWKV for beam search to predict words from sparse inputs. Experiments show participants achieved 23.3 words per minute with 99.2% top-3 accuracy, demonstrating reliable typing for motor-impaired users and constrained-input scenarios.",
    date: "2025-07-26",
    tags: "Language",
    img: "images/papers-images/img-20250726-1.png",
    link: "https://arxiv.org/abs/2507.19736"
  },
  {
    title: "Smooth Reading: Bridging the Gap of Recurrent LLM to Self-Attention LLM on Long-Context Tasks",
    description: "This paper, based on RWKV and other recurrent LLMs, proposes Smooth Reading—a chunk-wise inference method inspired by human reading strategies to address recurrent models' limitations in long-context tasks. By iteratively processing context in chunks and summarizing information, it reduces memory demands while preserving linear computational complexity. Experiments show RWKV and sliding-window LLMs with Smooth Reading match or exceed self-attention LLMs' performance on benchmarks like LongBench and NIAH, achieving 3× faster training and 2× faster inference at 64k context lengths.",
    date: "2025-07-25",
    tags: "General",
    img: "images/papers-images/img-20250725-1.png",
    link: "https://arxiv.org/abs/2507.19353"
  },
  {
    title: "DRWKV: Focusing on Object Edges for Low-Light Image Enhancement",
    description: "This paper, based on RWKV, proposes the DRWKV model for low-light image enhancement, prioritizing object edge preservation. It integrates Global Edge Retinex theory to decouple illumination and edge structures, introduces Evolving WKV Attention for spatial continuity modeling, and employs a Bilateral Spectrum Aligner with MS²-Loss for color alignment. Extensive benchmarks demonstrate superior PSNR, SSIM, and NIQE performance with low computational complexity, while enhancing downstream object tracking tasks.",
    date: "2025-07-24",
    tags: "Image",
    img: "images/papers-images/img-20250724-1.png",
    link: "https://arxiv.org/abs/2507.18594"
  },
  {
    title: "MSFF-RWKV : Single-Structure Multi-stage Feature Fusion Lightweight Super-Resolution Network",
    description: "This paper introduces MSFF-RWKV, a lightweight super-resolution network based on the RWKV architecture. It proposes a multi-stage feature fusion strategy using a single RWKV block that recursively integrates outputs with previous features to reduce parameters and computational costs. The model incorporates a Local Pixel Perception layer for adaptive pixel-level interactions and an ME-Shift module for multi-scale feature extraction. Experiments demonstrate state-of-the-art performance with a 0.14 dB PSNR gain and 26.6% parameter reduction.",
    date: "2025-07-15",
    tags: "Image",
    img: "images/papers-images/img-20250715-3.png",
    link: "https://link.springer.com/chapter/10.1007/978-981-96-9949-0_35"
  },
  {
    title: "An Efficient Image Fusion Network Exploiting Unifying Language and Mask Guidance",
    description: "This paper, based on RWKV, proposes an efficient image fusion framework leveraging language descriptions and semantic masks as guidance. It adapts RWKV into a bidirectional version using an efficient scanning strategy for image modality and introduces a multi-modal fusion module to integrate language and mask features. The lightweight network achieves state-of-the-art results across visible-infrared, multi-exposure, multi-focus, medical, hyperspectral-multispectral fusion, and pansharpening tasks.",
    date: "2025-07-23",
    tags: "Image",
    img: "images/papers-images/img-20250723-1.png",
    link: "https://ieeexplore.ieee.org/abstract/document/11091495"
  },
  {
    title: "U-RWKV: Lightweight medical image segmentation with direction-adaptive RWKV",
    description: "This paper proposes U-RWKV, a lightweight medical image segmentation framework leveraging the RWKV architecture. It introduces the Direction-Adaptive RWKV Module (DARM) with Dual-RWKV and QuadScan mechanisms to efficiently capture long-range dependencies while mitigating directional bias, and the Stage-Adaptive Squeeze-and-Excitation Module (SASE) to dynamically adapt feature extraction across stages. Experiments demonstrate state-of-the-art segmentation performance with high computational efficiency, making it suitable for resource-constrained healthcare settings.",
    date: "2025-07-15",
    tags: "Image",
    img: "images/papers-images/img-20250715-1.png",
    link: "https://arxiv.org/abs/2507.11415"
  },
  {
    title: "DEVR: Train an Efficient Vision-RWKV Model with Improved Knowledge Distillation",
    description: "This paper, based on RWKV, introduces DEVR, an efficient Vision-RWKV model enhanced through knowledge distillation. The authors redesign the RWKV block for vision tasks by adding 1D convolutions and a reversed-input branch to capture spatial details and improve channel interactions. They propose a novel distillation loss combining contrastive learning and traditional knowledge distillation to align features with a CNN teacher model. Evaluations demonstrate DEVR outperforms vanilla Vision-RWKV and DeiT in image classification, detection, and segmentation tasks while reducing computational costs and accelerating inference.",
    date: "2025-07-15",
    tags: "Image",
    img: "images/papers-images/img-20250715-2.png",
    link: "https://link.springer.com/chapter/10.1007/978-981-96-9794-6_29"
  },
  {
    title: "Scaling Context Requires Rethinking Attention",
    description: "This paper introduces power attention, an architectural layer derived from linear attention principles like those in RWKV, designed for efficient long-context sequence modeling. It addresses limitations of transformers and sub-quadratic architectures by enabling independent adjustment of state size via hyperparameter p, achieving balanced weight-state FLOP ratios. The authors develop optimized GPU kernels and demonstrate power attention's superiority in in-context learning and loss-per-FLOP over exponential and linear attention at long sequences.",
    date: "2025-07-06",
    tags: "General",
    img: "images/papers-images/img-20250706-1.png",
    link: "https://arxiv.org/abs/2507.04239"
  },
  {
    title: "AuroraLong: Bringing RNNs Back to Efficient Open-Ended Video Understanding",
    description: "This paper proposes AURORA LONG, a model that replaces the LLM component in MLLMs with a linear RNN language model (RWKV) to handle long video inputs efficiently. By combining visual token merging with linear RNN models and reordering tokens by size, the model achieves constant memory cost and high throughput. Despite having only 2B parameters and being trained on public data, AURORA LONG matches the performance of larger Transformer-based models on multiple video benchmarks, demonstrating the potential of linear RNNs for democratizing long video understanding.",
    date: "2025-07-03",
    tags: "3D/4D",
    img: "images/papers-images/img-20250703-1.png",
    link: "https://arxiv.org/abs/2507.02591"
  },
  {
    title: "EvRWKV: A RWKV Framework for Effective Event-guided Low-Light Image Enhancement",
    description: "This paper, based on RWKV, introduces EvRWKV, a novel framework for event-guided low-light image enhancement. It leverages a Cross-RWKV module for fine-grained temporal and cross-modal fusion between event and image data, and an Event Image Spectral Fusion Enhancer (EISFE) module for adaptive noise suppression and spatial alignment in frequency and spatial domains. Extensive experiments on real-world datasets demonstrate state-of-the-art performance in suppressing noise and restoring details in challenging low-light conditions.",
    date: "2025-07-01",
    tags: "Image",
    img: "images/papers-images/img-20250701-1.png",
    link: "https://arxiv.org/abs/2507.03184"
  },
  {
    title: "Out-of-Distribution Semantic Occupancy Prediction",
    description: "This paper introduces OccOoD, a framework integrating out-of-distribution (OoD) detection into 3D semantic occupancy prediction for autonomous driving. It proposes a Synthetic Anomaly Integration Pipeline to create datasets (VAA-KITTI and VAA-KITTI-360) and leverages an RWKV-based branch in Voxel-BEV Progressive Fusion to enhance OoD detection. Experimental results demonstrate state-of-the-art OoD detection performance while maintaining competitive occupancy prediction accuracy.",
    date: "2025-06-26",
    tags: "3D/4D",
    img: "images/papers-images/img-20250626-1.png",
    link: "https://arxiv.org/abs/2506.21185"
  },
  {
    title: "Accurate, fast, cheap: Choose three. Replacing Multi-Head-Attention with Bidirectional Recurrent Attention for Long-Form ASR",
    description: "This paper investigates replacing multi-head attention (MHA) with bidirectional recurrent attention (RA) layers, specifically RWKV and Mamba, in long-form automatic speech recognition (ASR) models. It demonstrates that bidirectional RA layers can match MHA accuracy while being more efficient, introduces Direction Dropout for improved accuracy/throughput trade-off, and presents a new alternating directions decoding mode.",
    date: "2025-06-24",
    tags: "Audio",
    img: "images/papers-images/img-20250624-1.png",
    link: "https://arxiv.org/abs/2506.19761"
  },
  {
    title: "SMNet: A Semantic Guided Mamba Network for Remote Sensing Change Detection",
    description: "This paper introduces SMNet, a remote sensing change detection model that integrates RWKV and Mamba architectures to enhance feature representation and global dependency capture. The model employs a Learnable Visual State Space (L-VSS) block, a multi-directional WKV (Mi-WKV) attention mechanism, and a Heterogeneous Pixel Fusion (HPF) module to improve semantic variation detection and feature circulation. Comprehensive evaluations on CD datasets demonstrate SMNet's superior performance compared to leading-edge techniques.",
    date: "2025-06-18",
    tags: "Image",
    img: "images/papers-images/img-20250618-1.png",
    link: "https://ieeexplore.ieee.org/abstract/document/11039697"
  },
  {
    title: "Exploring Diffusion with Test-Time Training on Efficient Image Restoration",
    description: "This paper introduces DiffRWKVIR, a framework integrating Test-Time Training with efficient diffusion for image restoration. It extends RWKV's parameterization to 2D scanning for global context awareness, accelerates processing via chunk-wise parallelism, and extracts compact image priors for faster training/inference. The method outperforms existing models in super-resolution and inpainting tasks.",
    date: "2025-06-17",
    tags: "Image",
    img: "images/papers-images/img-20250617-1.png",
    link: "https://arxiv.org/abs/2506.14541"
  },
  {
    title: "Blind Identification of Collective Motion Criticality using Sequence Model Predictive Entropy Variance",
    description: "This paper proposes a parameter-agnostic method using the RWKV-7 sequence model to detect critical transitions in collective motion systems by analyzing single-agent trajectory data. The model's predictive entropy variance peaks near critical noise levels, demonstrating robustness across system sizes and aligning with finite-size scaling principles.",
    date: "2025-06-16",
    tags: "Sequence",
    img: "images/papers-images/img-20250616-3.png",
    link: "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5297784"
  },
  {
    title: "Personalizable Long-Context Symbolic Music Infilling with MIDI-RWKV",
    description: "This paper introduces MIDI-RWKV, a novel model based on the RWKV-7 architecture, designed for personalizable, multi-track, long-context, and controllable symbolic music infilling. MIDI-RWKV enables efficient and coherent musical cocreation on edge devices and demonstrates effective finetuning for personalization in low-sample regimes. The model is evaluated on quantitative and qualitative metrics, showing superior performance in long-context infilling tasks compared to existing approaches.",
    date: "2025-06-16",
    tags: "Audio",
    img: "images/papers-images/img-20250616-1.png",
    link: "https://arxiv.org/abs/2506.13001"
  },
  {
    title: "A Parallel Processing Architecture for Long-Term Power Load Forecasting",
    description: "This paper proposes MP-RWKV, an enhanced architecture based on RWKV-TS, addressing challenges in long-term power load forecasting through parallel processing paths for temporal modeling. The model demonstrates superior performance over state-of-the-art baselines, maintaining robust accuracy across short-term and long-term horizons.",
    date: "2025-06-16",
    tags: "Sequence",
    img: "images/papers-images/img-20250616-2.png",
    link: "https://www.mdpi.com/2673-4591/97/1/26"
  },
  {
    title: "RWKV-IF: Efficient and Controllable RNA Inverse Folding via Attention-Free Language Modeling",
    description: "This paper introduces RWKV-IF, an attention-free RWKV language model-based framework for RNA inverse folding, treating structure-to-sequence generation as conditional language modeling. It employs Top-k sampling, temperature control, and G-C content biasing to generate accurate and biophysically meaningful sequences. The model demonstrates superior performance over traditional search-based methods, achieving higher accuracy and full match rates while reducing edit distance.",
    date: "2025-06-14",
    tags: "Sequence",
    img: "images/papers-images/img-20250614-1.png",
    link: "https://www.biorxiv.org/content/10.1101/2025.06.13.659654v1"
  },
  {
    title: "Med-URWKV: Pure RWKV With ImageNet Pre-training For Medical Image Segmentation",
    description: "This paper introduces Med-URWKV, a pure RWKV-based architecture for medical image segmentation that incorporates ImageNet pre-training via a pre-trained VRWKV encoder. It demonstrates comparable or superior performance to existing RWKV models trained from scratch, validating the effectiveness of leveraging pre-trained RWKV models in medical segmentation tasks.",
    date: "2025-06-12",
    tags: "Image",
    img: "images/papers-images/img-20250612-1.png",
    link: "https://arxiv.org/abs/2506.10858"
  },
  {
    title: "Vision-QRWKV: Exploring Quantum-Enhanced RWKV Models for Image Classification",
    description: "This paper introduces Vision-QRWKV, a hybrid quantum-classical extension of the RWKV architecture, integrating a variational quantum circuit into its channel mixing component for image classification tasks. The quantum-enhanced model outperforms its classical counterpart on datasets with subtle or noisy class distinctions, demonstrating potential for lightweight and efficient vision tasks.",
    date: "2025-06-07",
    tags: "Image",
    img: "images/papers-images/img-20250607-1.png",
    link: "https://arxiv.org/abs/2506.06633"
  },
  {
    title: "VisualRWKV-HM: Enhancing linear visual-language models via hybrid mixing",
    description: "This paper introduces VisualRWKV-HM, a linear complexity visual-language model that incorporates a hybrid mixing mechanism combining time mixing and cross state mixing. The model achieves state-of-the-art performance across single-image, multi-image, and multi-view benchmarks, demonstrating high computational efficiency and scalability. It significantly outperforms the vanilla VisualRWKV and other Transformer-based models in terms of speed and memory usage.",
    date: "2025-06-06",
    tags: "Image",
    img: "images/papers-images/img-20250606-1.png",
    link: "https://authors.elsevier.com/a/1lDfB5a7-G-6z3"
  },
  {
    title: "FEAT: Full-Dimensional Efficient Attention Transformer for Medical Video Generation",
    description: "Based on the WKV attention mechanism within the RWKV model architecture, this paper introduces the FEAT model, which elegantly addresses the challenges of inadequate channel interaction, prohibitive computational complexity, and crude denoising guidance in medical video generation through a unified spatial-temporal-channel attention framework. FEAT employs a linear complexity attention design that seamlessly integrates global channel attention with residual value guidance modules, delivering efficient and superior-quality medical video generation across diverse datasets.",
    date: "2025-06-05",
    tags: "3D/4D",
    img: "images/papers-images/img-20250605-1.png",
    link: "https://arxiv.org/abs/2506.04956"
  },
  {
    title: "Pan-Sharpening via Causal-Aware Feature Distribution Calibration",
    description: "This paper addresses frequency imbalance in pan-sharpening by leveraging causal inference to identify optimizer momentum as a confounding factor. It proposes a novel RWKV-based architecture with global receptive fields to model long-tailed high-frequency distributions and employs counterfactual reasoning for feature calibration, achieving state-of-the-art performance across benchmark datasets.",
    date: "2025-06-04",
    tags: "Image",
    img: "images/papers-images/img-20250604-1.png",
    link: "https://ieeexplore.ieee.org/abstract/document/11023855"
  },
  {
    title: "Diet-Seg: Dynamic Hardness-Aware Learning for Enhanced Brain Tumor Segmentation",
    description: "This paper introduces Diet-Seg, a novel brain tumor segmentation framework that integrates entropy-based pixel-wise hardness estimation with dynamic learning rate modulation. It employs an RWKV-based U-Net backbone to capture global spatial dependencies and an EdgeNet module to preserve tumor boundaries, achieving superior performance on BraTS datasets compared to state-of-the-art methods.",
    date: "2025-06-03",
    tags: "Image",
    img: "images/papers-images/img-20250603-1.png",
    link: "https://www.biorxiv.org/content/10.1101/2025.05.31.657149v1"
  },
  {
    title: "Relational Context Modeling for Improved Knowledge Graph Completion",
    description: "This paper proposes RCME, a hybrid model integrating RWKV for sequential modeling and dynamic embeddings with TuckER for robust relational decoding. The approach addresses limitations in existing knowledge graph completion methods by capturing contextual nuances and temporal dynamics, achieving superior performance on benchmark datasets.",
    date: "2025-06-01",
    tags: "Language",
    img: "images/papers-images/img-20250601-1.png",
    link: "https://www.engineeringletters.com/issues_v33/issue_6/EL_33_6_28.pdf"
  },
  {
    title: "URWKV: Unified RWKV Model with Multi-state Perspective for Low-light Image Restoration",
    description: "This paper, based on RWKV, introduces a Unified Receptance Weighted Key Value (URWKV) model for low-light image restoration, addressing dynamically coupled degradations through a multi-state perspective. The model customizes the RWKV block to perceive complex degradations using intra- and inter-stage states, featuring Luminance-adaptive Normalization (LAN) for scene-aware luminance modulation and a State-aware Selective Fusion (SSF) module for dynamic feature integration. URWKV outperforms state-of-the-art models with fewer parameters and computational resources.",
    date: "2025-05-29",
    tags: "Image",
    img: "images/papers-images/img-20250529-1.png",
    link: "https://arxiv.org/abs/2505.23068"
  },
  {
    title: "Thyroid nodule segmentation method integrating receiving weighted key-value architecture and spherical geometric features",
    description: "This paper proposes a thyroid nodule segmentation method integrating the receiving weighted key-value (RWKV) architecture and spherical geometry feature (SGF) sampling technology to address high computational complexity and image detail loss in ultrasound thyroid nodule segmentation. The method achieves precise segmentation through two-dimensional offset prediction and pixel-level sampling adjustments, and introduces a patch attention module (PAM) to optimize decoder feature maps, demonstrating superior performance on TN3K and DDTI datasets.",
    date: "2025-05-29",
    tags: "Image",
    img: "images/papers-images/img-20250529-2.png",
    link: "https://pubmed.ncbi.nlm.nih.gov/40566780/"
  },
  {
    title: "RainRWKV: a deep RWKV model for video deraining",
    description: "This paper introduces RainRWKV, a deep RWKV model tailored for video deraining, which enhances low-frequency features using a wavelet transform shift mechanism and captures high-frequency details through a tubelet embedding mechanism. The model achieves state-of-the-art performance on video deraining tasks.",
    date: "2025-05-24",
    tags: "3D/4D",
    img: "images/papers-images/img-20250524-1.png",
    link: "https://link.springer.com/article/10.1007/s00371-025-03965-y"
  },
  {
    title: "DualComp: End-to-End Learning of a Unified Dual-Modality Lossless Compressor",
    description: "This paper proposes DualComp, the first unified and lightweight lossless compressor for both image and text data. Built on the RWKV-7 backbone, it introduces modality-unified tokenization, modality-switching contextual learning, and modality-routing mixture-of-experts to handle modality heterogeneity efficiently. DualComp achieves near real-time inference on desktop CPUs and matches or surpasses SOTA methods with fewer parameters.",
    date: "2025-05-22",
    tags: "General",
    img: "images/papers-images/img-20250522-1.png",
    link: "https://arxiv.org/abs/2505.16256"
  },
  {
    title: "ModRWKV: Transformer Multimodality in Linear Time",
    description: "This paper introduces ModRWKV, a multimodal framework based on the RWKV7 architecture, which achieves efficient multimodal information fusion through dynamically adaptable heterogeneous modality encoders. The framework leverages pretrained RWKV7 weights for initialization, demonstrating competitive performance and computational efficiency compared to traditional Transformer-based multimodal models.",
    date: "2025-05-20",
    tags: "General",
    img: "images/papers-images/img-20250520-1.png",
    link: "https://arxiv.org/abs/2505.14505"
  },
  {
    title: "Quantum-Enhanced Channel Mixing in RWKV Models for Time Series Forecasting",
    description: "This paper introduces QuantumRWKV, a hybrid quantum-classical extension of the RWKV model, replacing the feedforward network with a variational quantum circuit. Experiments on synthetic time-series tasks show quantum-enhanced performance in nonlinear or chaotic dynamics, while classical models excel in tasks with sharp discontinuities.",
    date: "2025-05-18",
    tags: "Sequence",
    img: "images/papers-images/img-20250518-1.png",
    link: "https://arxiv.org/abs/2505.13524"
  },
  {
    title: "Maximizing Asynchronicity in Event-based Neural Networks",
    description: "This paper introduces EVA, a novel asynchronous-to-synchronous (A2S) framework leveraging RWKV-6 architecture for event-based vision tasks. By adapting linear attention and self-supervised learning from NLP, EVA achieves highly expressive and generalizable event-by-event representations, outperforming prior A2S methods on recognition tasks and achieving 47.7 mAP on Gen1 detection tasks.",
    date: "2025-05-16",
    tags: "Image",
    img: "images/papers-images/img-20250516-1.png",
    link: "https://arxiv.org/abs/2505.11165"
  },
  {
    "title": "BioRWKV: RWKV Large Model Inspired by Biological Brain Inspired",
    "description": "BioRWKV uses leaky integrate-and-fire neurons, event timing, and spike-timing-dependent plasticity in a spiking sequence model. The authors also introduce BioViRWKV, a vision variant with patch embeddings and positional encoding.",
    "date": "2025-05-16",
    "tags": "General",
    "img": "images/papers-images/img-20250516-2.jpg",
    "link": "https://doi.org/10.1109/icicr65456.2025.00153"
  },
  {
    title: "Spatio-Temporal Weighted Graph Reason Learning for Multivariate Time-Series Anomaly Detection",
    description: "This paper introduces the Spatio-Temporal Weighted Graph Reasoning Learning (STWGRL) framework for multivariate time-series anomaly detection in IoT systems. It proposes a D-RWKV module for efficient temporal feature modeling and a TaGAA module for adaptive graph aggregation, achieving high accuracy with low latency and reliability.",
    date: "2025-05-12",
    tags: "Sequence",
    img: "images/papers-images/img-20250512-1.png",
    link: "https://ieeexplore.ieee.org/abstract/document/11002535"
  },
  {
    title: "Multi-View Learning with Context-Guided Receptance for Image Denoising",
    description: "This paper introduces CRWKV, a novel model for real-world image denoising that combines multi-view feature integration with efficient sequence modeling. The proposed approach features a Context-guided Token Shift (CTS) mechanism to capture spatial noise correlations and a Frequency Mix (FMix) module for frequency-domain noise isolation. By implementing a Bidirectional WKV (BiWKV) mechanism, the model achieves full pixel-sequence interaction with linear computational complexity. Experimental results demonstrate superior performance over state-of-the-art methods across multiple datasets while reducing inference time by up to 40%, effectively preserving fine details in complex noise scenarios.",
    date: "2025-05-05",
    tags: "Image",
    img: "images/papers-images/img-20250505-1.png",
    link: "https://arxiv.org/abs/2505.02705"
  },
  {
    title: "RADLADS: Rapid Attention Distillation to Linear Attention Decoders at Scale",
    description: "This paper introduces RADLADS, a method for efficiently converting softmax attention transformers into linear attention decoder models. The approach requires only 350-700M tokens (0.005% of original training data) and under $2,000 USD to convert large models up to 72B parameters while maintaining performance. The authors present new RWKV-variant architectures and demonstrate state-of-the-art results on language benchmarks through a three-step distillation process involving attention alignment, knowledge distillation, and context extension.",
    date: "2025-05-05",
    tags: "General",
    img: "images/papers-images/img-20250505-2.png",
    link: "https://arxiv.org/abs/2505.03005"
  },
  {
    title: "RWKVQuant: Quantizing the RWKV Family with Proxy Guided Hybrid of Scalar and Vector Quantization",
    description: "This paper addresses the challenges of quantizing RWKV models, a modern RNN architecture with Transformer-like performance, for efficient deployment on resource-constrained devices. The authors identify key limitations in existing post-training quantization methods when applied to RWKV, including non-linear operator interference and uniform weight distribution issues. They propose RWKVQuant, a framework combining coarse-to-fine proxy guidance for adaptive scalar/vector quantization selection and codebook optimization for RWKV's unique element-wise multiplication operations. Experimental results demonstrate 3-bit quantization with <1% accuracy loss and 2.14× speedup on RWKV-6-14B, outperforming standalone quantization approaches across language and vision tasks.",
    date: "2025-05-02",
    tags: "General",
    img: "images/papers-images/img-20250502-1.png",
    link: "https://arxiv.org/abs/2505.03803"
  },
  {
    "title": "Explaining Modern Gated-Linear RNNs via a Unified Implicit Attention Formulation",
    "description": "The authors derive an implicit attention formulation for gated linear recurrent networks. They fine-tune the final layer of a 430M-parameter RWKV model on IMDb and perturb its inputs to identify words that influence sentiment predictions.",
    "date": "2025-05-01",
    "tags": "Language",
    "img": "images/papers-images/img-20250501-1.jpg",
    "link": "https://proceedings.iclr.cc/paper_files/paper/2025/hash/4db16435e3a5a2ef3fc39b8f0d12498d-Abstract-Conference.html"
  },
  {
    title: "Multiple Span Bidirectional RWKV Network for Infrared Image Super‑Resolution",
    description: "This paper introduces MSB-RWKV, an efficient model for infrared image super-resolution that addresses the computational limitations of Transformers while maintaining global dependency modeling. The proposed method combines a Multiple Span Bidirectional WKV (MSB-WKV) attention mechanism with linear complexity for efficient 2D spatial correlation capture and a Wide Token Shift layer to enhance local context restoration. A prompt projection module further adapts to degradation diversity through learnable visual prompts. Experimental results demonstrate superior performance over state-of-the-art methods in both synthetic and real-world datasets, achieving enhanced detail reconstruction with reduced computational overhead.",
    date: "2025-04-30",
    tags: "Image",
    img: "images/papers-images/img-20250430-2.png",
    link: "https://link.springer.com/article/10.1007/s13042-025-02644-7"
  },
  {
    title: "RWKV-X: A Linear Complexity Hybrid Language Model",
    description: "RWKV-X introduces a hybrid architecture combining RWKV's efficiency for short-range modeling with a sparse attention mechanism for long-range context. It achieves linear-time training complexity and constant-time inference decoding while maintaining performance on both short and long-context tasks. The model demonstrates near-perfect accuracy on 64K-token passkey retrieval and outperforms prior RWKV variants in long-context benchmarks. RWKV-X enables stable decoding up to 1 million tokens, offering a scalable solution for general-purpose language modeling through optimized KV cache management and long-context continual pretraining strategies.",
    date: "2025-04-30",
    tags: "General",
    img: "images/papers-images/img-20250430-1.png",
    link: "https://arxiv.org/abs/2504.21463"
  },
  {
    "title": "WuNeng: Hybrid State with Attention",
    "description": "WuNeng combines RWKV-7's recurrent state with attention. The authors describe knowledge distillation, supervised fine-tuning, and preference fine-tuning and report training settings and language model evaluations for each stage.",
    "date": "2025-04-27",
    "tags": "General",
    "img": "images/papers-images/img-20250427-1.jpg",
    "link": "https://arxiv.org/abs/2504.19191"
  },
  {
    "title": "Cross-attention for State-based model RWKV-7",
    "description": "CrossWKV combines cross-attention for RWKV-7 with low-rank adaptation to condition image generation on text. The authors report preliminary ImageNet experiments and identify the FID and CLIP scores as still under verification.",
    "date": "2025-04-19",
    "tags": "Image",
    "img": "images/papers-images/img-20250419-1.jpg",
    "link": "https://arxiv.org/abs/2504.14260"
  },
  {
    title: "Zig-RiR: Zigzag RWKV-in-RWKV for Efficient Medical Image Segmentation",
    description: "This paper proposes Zig-RiR, a nested RWKV architecture for efficient medical image segmentation. Addressing the quadratic complexity limitations of transformer-based methods, Zig-RiR combines Outer and Inner RWKV blocks to capture global and local features while maintaining spatial continuity through zigzag scanning. The method treats image patches as 'visual sentences' and sub-patches as 'visual words', enabling linear computational complexity. Experiments on 2D and 3D medical datasets demonstrate 14.4× faster inference and 89.5% reduced GPU memory usage compared to state-of-the-art methods while achieving superior segmentation accuracy.",
    date: "2025-04-17",
    tags: "Image",
    img: "images/papers-images/img-20250417-1.png",
    link: "https://ieeexplore.ieee.org/document/10969076"
  },
  {
    title: "RGB-Event based Pedestrian Attribute Recognition: A Benchmark Dataset and An Asymmetric RWKV Fusion Framework",
    description: "This paper introduces EventPAR, the first large-scale RGB-Event pedestrian attribute recognition dataset containing 100K aligned samples with 50 attributes spanning appearance and emotional dimensions. To address RGB camera limitations in challenging conditions, the authors propose an RWKV-based framework featuring asymmetric fusion of spatial RGB features and temporal event data through similarity-based token filtering. The method achieves state-of-the-art performance on three datasets, demonstrating improved robustness through multi-modal fusion while maintaining computational efficiency via linear attention mechanisms.",
    date: "2025-04-14",
    tags: "Image",
    img: "images/papers-images/img-20250414-1.png",
    link: "https://arxiv.org/abs/2504.10018"
  },
  {
    "title": "Millions of States: Designing a Scalable MoE Architecture with RWKV-7 Meta-learner",
    "description": "The authors add a Meta-State layer to RWKV-7 and report training losses for four model sizes on The Pile. They also discuss how greater state capacity could support a mixture-of-experts architecture.",
    "date": "2025-04-11",
    "tags": "General",
    "img": "images/papers-images/img-20250411-1.jpg",
    "link": "https://arxiv.org/abs/2504.08247"
  },
  {
    "title": "Do Transformer Interpretability Methods Transfer to RNNs?",
    "description": "The authors fine-tune a 7B-parameter RWKV-v5 model on OpenHermes 2.5 and intervene on its activations to steer responses. They test whether interpretability methods developed for Transformers also apply to recurrent language models.",
    "date": "2025-04-11",
    "tags": "Language",
    "img": "images/papers-images/img-20250411-2.jpg",
    "link": "https://ojs.aaai.org/index.php/AAAI/article/view/34969"
  },
  {
    title: "MolRWKV: Conditional Molecular Generation Model Using Local Enhancement and Graph Enhancement",
    description:"This paper introduces MolRWKV, a conditional molecular generation model built upon the RWKV architecture. It leverages RWKV's efficient sequence processing capabilities (combining RNN efficiency and Transformer parallelism) for handling SMILES strings. To enhance performance for chemical tasks, MolRWKV integrates CNN for local sequence features and GCN for graph-based scaffold information. Experiments show this RWKV-based model achieves comparable or improved results versus baselines in generating molecules under specific conditions, demonstrating the potential of the RWKV architecture when adapted and enhanced for the molecular domain.",
    date: "2025-04-10",
    tags: "Sequence",
    img: "images/papers-images/img-20250410-1.png",
    link: "https://onlinelibrary.wiley.com/doi/abs/10.1002/jcc.70100"
  }, 
  {
    title: "Kinematic Modeling of a 7-DOF Tendon-Like-Driven Robot Based on Optimization and Deep Learning",
    description: "This paper presents a 7-DOF tendon-driven redundant robot (TDR7) using a weighted inverse kinematics optimization algorithm (SWGPM-TDR7) and a deep learning fine-tuning model (RWKV-TDR7). The SWGPM-TDR7 integrates joint constraints, singularity avoidance, and energy minimization for efficient trajectory planning, while RWKV-TDR7 combines recurrent networks and self-attention mechanisms to reduce computational complexity in trajectory fitting. Experimental results demonstrate high accuracy in forward/inverse kinematics and trajectory tracking, offering solutions for medical and industrial robotic systems requiring flexible, stable motion control.",
    date: "2025-04-07",
    tags: "3D/4D",
    img: "images/papers-images/img-20250407-1.png",
    link: "https://onlinelibrary.wiley.com/doi/abs/10.1002/rob.22544"
  },
  {
    "title": "State Tuning: State-based Test-Time Scaling on RWKV-7",
    "description": "The authors freeze RWKV-7's weights and optimize its recurrent state to adapt to a task with additional test-time computation. In the published benchmark table, the authors identify only the baseline scores as verified.",
    "date": "2025-04-07",
    "tags": "Language",
    "img": "images/papers-images/img-20250407-2.jpg",
    "link": "https://arxiv.org/abs/2504.05097"
  },
  {
    "title": "RWKVTTS: Yet another TTS based on RWKV-7",
    "description": "RWKVTTS uses RWKV-7 to model text and speech sequences for text-to-speech synthesis. The authors report subjective listening results and release synthesis code and model weights.",
    "date": "2025-04-04",
    "tags": "Audio",
    "img": "images/papers-images/img-20250404-1.jpg",
    "link": "https://arxiv.org/abs/2504.03289"
  },
  {
    title: "DREMnet: An Interpretable Denoising Framework for Semi-Airborne Transient Electromagnetic Signal",
    description:" The paper utilizes the RWKV architecture for data processing, introducing a context-WKV mechanism and implementing bidirectional signal modeling. By stacking embeddings, it preserves the powerful local perception capabilities of convolutional networks. Experimental results on test datasets demonstrate that the DREMnet method outperforms existing techniques, with processed field data more accurately reflecting theoretical signals and enhancing the ability to identify underground electrical structures.",
    date: "2025-03-28",
    tags: "Sequence",
    img: "images/papers-images/img-20250328-1.png",
    link: "https://arxiv.org/abs/2503.22223"
  }, 
  {
    title: "Geometry-Aware RWKV for Heterogeneous Light Field Spatial Super-Resolution",
    description: " The paper designs a texture transfer module with channel correlation and a spatial angle correction module based on RWKV. Additionally, it employs a geometry-aware RWKV to capture the intrinsic collective structure of squares. Experimental results demonstrate that the proposed method outperforms state-of-the-art approaches in both quantitative and qualitative comparisons, while achieving greater efficiency in terms of inference time and memory usage.",
    date: "2025-03-27",
    tags: "Image",
    img: "images/papers-images/img-20250327-1.png",
    link: "https://ieeexplore.ieee.org/abstract/document/10943155"
  }, 
  {
    title: "RSRWKV: A Linear-Complexity 2D Attention Mechanism for Efficient Remote Sensing Vision Task",
    description: "The paper proposes RSRWKV, which features a novel two-dimensional WKV scanning mechanism that connects sequence processing with two-dimensional spatial reasoning while maintaining linear complexity. It achieves multi-directional isotropic context aggregation. Experimental results demonstrate that RSRWKV outperforms convolutional neural networks and Transformer baselines on classification, detection, and segmentation tasks across various datasets, providing a scalable solution for high-resolution remote sensing analysis.",
    date: "2025-03-26",
    tags: "Image",
    img: "images/papers-images/img-20250326-1.png",
    link: "https://arxiv.org/abs/2503.20382"
  }, 
  {
    title: "RWKV-7 \"Goose\" with Expressive Dynamic State Evolution",
    description: "The paper proposes RWKV-7 \"Goose,\" a novel sequence modeling architecture that achieves state-of-the-art performance in multilingual tasks at the 3 billion parameter scale, matching top English models with significantly fewer training tokens. RWKV-7 requires only constant memory and computation per token during inference, enabling efficient state tracking and recognition of all regular languages. It surpasses Transformer capabilities under standard complexity conjectures and demonstrates strong performance on long-context tasks. The paper also releases a 3.1 trillion token multilingual corpus and pre-trained models ranging from 0.19B to 2.9B parameters, showcasing RWKV-7's scalability and efficiency.",
    date: "2025-03-19",
    tags: "General",
    img: "images/papers-images/img-20250319-1.png",
    link: "https://arxiv.org/abs/2503.14456"
  }, 
  {
    title: "CMGN: Text GNN and RWKV MLP-mixer combined with cross-feature fusion for fake news detection",
    description: "he paper proposes a novel cross-feature fusion network, CMGN, combining Text Graph Neural Networks (GNN) and RWKV MLP-mixer for fake news detection. The RWKV MLP-mixer processes news text by replacing self-attention with MLP layers to capture deep semantic features, while Text GNN models relationships among supplementary texts (e.g., titles, locations) as graph nodes. A cross-feature fusion mechanism integrates these features dynamically. Evaluated on LIAR, FA-KES, IFND, and CHEF datasets, CMGN outperforms existing methods, demonstrating enhanced accuracy. Focal loss addresses class imbalance, and ablation studies confirm RWKV's critical role in feature extraction. The model advances fake news detection by synergizing graph-based relational modeling and efficient text-sequence processing via RWKV.",
    date: "2025-03-12",
    tags: "Language",
    img: "images/papers-images/img-20250312-1.png",
    link: "https://www.sciencedirect.com/science/article/abs/pii/S0925231225004837"
  },  
  {
    title: "Linear attention based spatiotemporal multi graph GCN for traffic flow prediction",
    description: "The paper proposes LASTGCN, a deep learning model for traffic flow prediction, integrating a Multi-Factor Fusion Unit (MFF-unit) to dynamically merge meteorological data, a multi-graph convolutional network for spatial correlations, and the Receptance Weighted Key Value (RWKV) block. The RWKV mechanism replaces traditional Transformer attention with linear attention, reducing computational complexity while efficiently capturing long-term dependencies in traffic sequences. By combining RWKV's parallelizable training and RNN-like inference, the model achieves high efficiency for mid-term traffic management. Experiments on real-world datasets (PeMSD) demonstrate superior accuracy and robustness, especially for long-term predictions, outperforming state-of-the-art methods. External factors like weather integration further enhance performance.",
    date: "2025-03-10",
    tags: "Sequence",
    img: "images/papers-images/img-20250310-1.png",
    link: "https://www.nature.com/articles/s41598-025-93179-y"
  },
  {
    title: "BlackGoose Rimer: Harnessing RWKV-7 as a Simple yet Superior Replacement for Transformers in Large-Scale Time Series Modeling",
    description: "This paper introduces the integration of the RWKV-7 architecture into the Timer model for time series modeling. By leveraging its time mix and channel mix components, the proposed method achieves significant performance improvements of 1.13x to 43.3x with a 4.5x reduction in training time using only 1/23 of the original parameters.",
    date: "2025-03-08",
    tags: "Sequence",
    img: "images/papers-images/img-20250308-1.png",
    link: "https://arxiv.org/abs/2503.06121"
  },
  {
    title: "Toward Comprehensive Semantic Prompt for Region Contrastive Learning Underwater Image Enhancement",
    description: "The paper proposes SRCNet, an underwater image enhancement network integrating semantic guidance and region contrastive learning. The method introduces a semantic-aware RWKV block that leverages the global perception capability of RWKV architecture while incorporating semantic prompts to preserve regional color consistency and structural details. By combining RWKV's efficient attention mechanism with semantic-aware constraints, the network reduces interference from irrelevant pixels across different underwater regions. A novel region contrastive learning strategy further enhances degradation-sensitive feature learning through multi-perspective negative sample utilization. Experimental results demonstrate superior performance over state-of-the-art methods in restoring color accuracy and detail clarity for underwater images.",
    date: "2025-03-07",
    tags: "Image",
    img: "images/papers-images/img-20250307-5.png",
    link: "https://ieeexplore.ieee.org/abstract/document/10888780"
  },
  {
    title: "ID-RWKV: Image Deraining RWKV",
    description: "The paper proposes ID-RWKV, a novel image deraining framework leveraging the Receptance Weighted Key Value (RWKV) architecture to address Transformer's quadratic complexity limitations. By replacing self-attention with linear-complexity RWKV blocks, the model efficiently captures local-global dependencies through LG-WKV mechanisms in U-shaped networks. It introduces a multi-stage progressive deraining strategy with Fourier enhancement modules and deep-shallow feature fusion (DSFFM) to preserve background details. Experiments show ID-RWKV outperforms state-of-the-art Transformer-based methods on synthetic and real datasets while using fewer parameters (12.38M) and lower computation (60.2G FLOPs), demonstrating RWKV's potential in 2D vision tasks.",
    date: "2025-03-07",
    tags: "Image",
    img: "images/papers-images/img-20250307-3.png",
    link: "https://ieeexplore.ieee.org/abstract/document/10889384"
  },
  {
    title: "HFE-RWKV: High-Frequency Enhanced RWKV Model for Efficient Left Ventricle Segmentation in Pediatric Echocardiograms",
    description: "The paper proposes High-Frequency Enhanced RWKV (HFE-RWKV), a novel model integrating RWKV's efficient recurrent architecture with high-frequency feature enhancement for pediatric left ventricle segmentation in echocardiograms. By redesigning RWKV's spatial mixing module to explicitly amplify boundary-related high-frequency components and introducing space-frequency consistency loss, the model achieves superior shape-aware segmentation while maintaining computational efficiency. Compared to U-Mamba, HFE-RWKV improves Dice scores by 2% using only 67% parameters and 26% computational costs, demonstrating RWKV's adaptability for medical imaging tasks requiring both precision and resource efficiency.",
    date: "2025-03-07",
    tags: "Image",
    img: "images/papers-images/img-20250307-2.png",
    link: "https://ieeexplore.ieee.org/abstract/document/10888300"
  },
  {
    title: "RWKVMatch: Vision RWKV-based Multi-scale Feature Matching Network for Unsupervised Deformable Medical Image Registration",
    description: "The paper proposes RWKVMatch, a Vision-RWKV-based deformable medical image registration framework combining global attention and cross-fusion mechanisms. By extending RWKV to 3D Vision-RWKV blocks, it effectively captures spatial features in volumetric medical images while maintaining linear computational complexity. The cross-fusion blocks enable inter-image feature integration, complemented by elastic transformation augmentation to improve robustness. Evaluated on brain MRI datasets (LPBA40/IXI), RWKVMatch achieves state-of-the-art performance with 0.704 DSC on LPBA40 and reduced foldings (0.154% negative Jacobian), demonstrating RWKV's superiority in balancing registration accuracy and efficiency compared to CNN/Transformer/Mamba-based methods.",
    date: "2025-03-07",
    tags: "Image",
    img: "images/papers-images/img-20250307-4.png",
    link: "https://ieeexplore.ieee.org/abstract/document/10888484"
  },
  {
    title: "Flare-Aware RWKV for Flare Removal",
    description: "The paper proposes Flare-RWKV, a novel RWKV-based architecture for lens flare removal in images. By integrating a lightweight flare detection network with a restoration network built upon RWKV's efficient scanning mechanism (capturing global dependencies with linear complexity) and token shift mechanism (enhancing local context awareness), the method addresses flare-specific challenges. Key innovations include Flare-Aware Feature Selection (FAFS) that prioritizes background reconstruction using detected flare masks. Compared to UNet and transformer variants, Flare-RWKV demonstrates superior performance on synthetic and real-world datasets while maintaining parameter efficiency, establishing RWKV's effectiveness in flare removal tasks.",
    date: "2025-03-07",
    tags: "Image",
    img: "images/papers-images/img-20250307-1.png",
    link: "https://ieeexplore.ieee.org/abstract/document/10888487"
  },
  {
    title: "Delta-WKV: A Novel Meta-in-Context Learner for MRI Super-Resolution",
    description: "The paper proposes Delta-WKV, a novel linear Transformer model for MRI super-resolution, integrating Meta-in-Context Learning (MiCL) and the Delta rule to dynamically adjust weights during inference for efficient local-global pattern recognition. Inspired by RWKV, Delta-WKV employs a quad-directional scanning mechanism and replaces traditional MLPs with a channel-mixing network, enhancing long-range dependency capture while preserving high-frequency details. Evaluated on IXI and fastMRI datasets, Delta-WKV achieves state-of-the-art PSNR/SSIM scores with 15% faster training and inference than SwinIR and MambaIR, demonstrating efficiency for clinical applications.",
    date: "2025-02-28",
    tags: "Image",
    img: "images/papers-images/img-20250228-1.png",
    link: "https://arxiv.org/abs/2502.20852"
  },
  {
    title: "TabulaTime: A Novel Multimodal Deep Learning Framework for Advancing Acute Coronary Syndrome Prediction through Environmental and Clinical Data Integration",
    description: "The paper proposes TabulaTime, a novel multimodal deep learning framework integrating clinical and environmental time-series data to improve Acute Coronary Syndrome (ACS) prediction. Key innovations include the PatchRWKV module, which combines recurrent neural networks (RNNs) and attention mechanisms for efficient time-series feature extraction with linear computational complexity. This module outperforms state-of-the-art models (e.g., Transformers, LSTMs) in capturing temporal dependencies. Experimental results show a 20.5% accuracy improvement over traditional methods, highlighting the significance of integrating air pollution data. The framework enhances interpretability through attention mechanisms, identifying critical predictors like systolic blood pressure and PM₁₀.",
    date: "2025-02-24",
    tags: "Sequence",
    img: "images/papers-images/img-20250224-1.png",
    link: "https://arxiv.org/abs/2502.17049v1"
  },
  {
    title: "Rwkv-vg: visual grounding with RWKV-driven encoder-decoder framework",
    description: "The paper proposes RWKV-VG, a novel visual grounding framework entirely built on the RWKV architecture. Unlike traditional CNN- or Transformer-based approaches, RWKV-VG leverages RWKV’s hybrid design, which combines RNN-like sequential processing and Transformer-like attention, to efficiently model intra-modal and cross-modal interactions. The framework employs RWKV-driven visual and linguistic encoders, a visual-linguistic decoder, and a learnable [REG] token for box regression. Evaluations on ReferItGame and RefCOCO benchmarks demonstrate state-of-the-art performance, surpassing Transformer-based methods like TransVG in accuracy and convergence speed. Ablation studies highlight the critical role of RWKV modules and the [REG] token placement. This work establishes RWKV as a competitive architecture for vision-language tasks, offering computational efficiency without sacrificing precision.",
    date: "2025-02-21",
    tags: "Image",
    img: "images/papers-images/img-20250221-1.png",
    link: "https://link.springer.com/article/10.1007/s00530-025-01720-w"
  },
  {
    "title": "Enhancing RWKV-based Language Models for Long-Sequence Text Generation",
    "description": "The authors add position-aware shifts, local convolutions, and routing gates to an RWKV language model. They compare text generation across configurations and measure inference time with short context windows.",
    "date": "2025-02-21",
    "tags": "Language",
    "img": "images/papers-images/img-20250221-2.jpg",
    "link": "https://arxiv.org/abs/2502.15485"
  },
  {
    "title": "Exploring RWKV for Sentence Embeddings: Layer-wise Analysis and Baseline Comparison for Semantic Similarity",
    "description": "The authors extract sentence embeddings from different hidden layers of pretrained RWKV-v6-Finch-1B6 and compare them with human semantic labels on MRPC. In this zero-shot experiment, RWKV had lower Spearman correlation than the GloVe baseline.",
    "date": "2025-02-20",
    "tags": "Language",
    "img": "images/papers-images/img-20250220-1.jpg",
    "link": "https://arxiv.org/abs/2502.14620"
  },
  {
    title: "Substation equipment non-rigid defect detection via receptance weighted key value-based causality-aware networks",
    description: "The paper proposes a causal - aware equipment defect detection framework based on the RWKV architecture to address non - rigid defect detection and long - tailed distribution issues in substation equipment. The RWKV architecture, with its global receptive field, enhances defect feature extraction. It's integrated with other modules in the framework. Experiments show this framework outperforms baseline methods, validating its effectiveness.",
    date: "2025-02-13",
    tags: "Image",
    img: "images/papers-images/img-20250213-1.png",
    link: "https://link.springer.com/article/10.1007/s11760-025-03852-y"
  },
  {
    title: "Linear Attention Modeling for Learned Image Compression",
    description: "The paper proposes LALIC, a linear attention-based learned image compression framework utilizing Bi-RWKV blocks for efficient feature extraction. By integrating bidirectional RWKV (BiWKV) attention and Omni-Shift modules, LALIC captures global dependencies and local context in 2D latent representations with linear complexity. A novel RWKV-based Spatial-Channel Context Model (RWKV-SCCTX) further enhances entropy modeling by exploiting spatial and channel redundancies. Experiments demonstrate that LALIC outperforms VTM-9.1 by up to -17.32% in BD-rate across Kodak, Tecnick, and CLIC datasets, achieving competitive rate-distortion performance with lower computational overhead compared to transformer-based methods. This work highlights RWKV's effectiveness in balancing efficiency and compression quality for high-resolution images.",
    date: "2025-02-09",
    tags: "Image",
    img: "images/papers-images/img-20250209-2.png",
    link: "https://arxiv.org/abs/2502.05741"
  },
  {
    title: "Training Language Models for Social Deduction with Multi-Agent Reinforcement Learning",
    description: "The paper proposes training language models for social deduction games using multi-agent reinforcement learning (MARL), focusing on natural language communication without human demonstrations. By integrating 'istening' (predicting imposters from discussions) and 'speaking' (rewarding messages that shift others' beliefs), the framework employs the RWKV model—a recurrent architecture with linear attention—to efficiently handle long gameplay sequences and reduce computational overhead. Results show RWKV-based agents outperform standard RL methods, doubling win rates and exhibiting human-like strategies such as evidence-based accusations. The choice of RWKV addresses challenges in scalability and context length, critical for real-time multi-agent interactions.",
    date: "2025-02-09",
    tags: "Language",
    img: "images/papers-images/img-20250209-1.png",
    link: "https://arxiv.org/abs/2502.06060"
  },
  {
    title: "RWKV-UI: UI Understanding with Enhanced Perception and Reasoning",
    description: "The paper proposes the RWKV-UI, a visual language model based on the RWKV architecture, designed for high-resolution UI understanding. It addresses information loss and reasoning limitations in existing VLMs by integrating three visual encoders (SIGLIP, DINO, SAM) with a partition-encoding strategy to process 4096×4096 UI images while preserving details. Leveraging RWKV’s efficient RNN-based structure, the model combines layout detection and Chain-of-Thought (CoT) visual prompts to enhance spatial reasoning and multi-step interaction prediction. Experiments demonstrate superior performance on UI tasks, outperforming larger models in action grounding and element recognition. RWKV-UI highlights RWKV’s adaptability in multimodal scenarios through efficient feature fusion and reasoning mechanisms.",
    date: "2025-02-06",
    tags: "Image",
    img: "images/papers-images/img-20250206-1.png",
    link: "https://arxiv.org/abs/2502.03971"
  },
  {
    title: "Exploring Linear Attention Alternative for Single Image Super-Resolution",
    description: "The paper proposes the OmniRWKVSR model for single-image super-resolution, integrating the Receptance Weighted Key Value (RWKV) architecture with novel feature extraction techniques (VRSM and VRCM) to address computational complexity and reconstruction quality. By leveraging RWKV's linear computational efficiency and hybrid RNN-Transformer strengths, the model avoids quadratic attention costs while enhancing multi-scale feature capture. Experimental results demonstrate superior performance over MambaIR and SwinIR, achieving 0.26% PSNR and 0.16% SSIM improvements in 4× upscaling tasks, along with 15% faster training. The work highlights RWKV's effectiveness in balancing efficiency and image restoration quality, particularly for remote sensing applications.",
    date: "2025-02-01",
    tags: "Image",
    img: "images/papers-images/img-20250201-1.png",
    link: "https://arxiv.org/abs/2502.00404"
  },
  {
    title: "RWKV-Lite: Deeply Compressed RWKV for Resource-Constrained Devices",
    description: "The paper proposes the RWKV-Lite, a suite of compression techniques tailored for the RNN-based RWKV architecture to enable efficient deployment on resource-constrained devices. By combining low-rank approximations for projection matrices, sparsity-aware predictors for FFN layers, embedding caching, and hierarchical weight decomposition for classification heads, the approach reduces RWKV's memory footprint by 3.4–5× with minimal accuracy loss. Compared to similarly accurate transformer-based models, RWKV-Lite achieves 4× lower memory usage while retaining computational efficiency. The work highlights RWKV's adaptability to compression and its potential as a lightweight alternative to transformers for edge applications.",
    date: "2025-01-31",
    tags: "General",
    img: "images/papers-images/img-20250131-1.png",
    link: "https://arxiv.org/abs/2412.10856"
  },
  {
    title: "ARWKV: Pretrain is not what we need, an RNN-Attention-Based Language Model Born from Transformer",
    description: "The paper proposes ARWKV, an RNN-attention-based language model derived from the RWKV architecture, aiming to enhance expressiveness and state-tracking capabilities beyond transformers. By distilling knowledge from transformer-based models like Qwen2.5 into RNNs, ARWKV replaces self-attention with the RWKV-7 time-mixing module, enabling efficient training on limited resources (e.g., a 7B model on a single A100 GPU). The method involves three stages: attention alignment, knowledge distillation, and supervised fine-tuning. Evaluations show competitive performance on benchmarks, though architectural mismatches between teacher-student scales may degrade results. The work bridges transformer efficiency with RNN strengths, highlighting RWKV’s potential for hybrid architectures.",
    date: "2025-01-26",
    tags: "General",
    img: "images/papers-images/img-20250126-1.png",
    link: "https://arxiv.org/abs/2501.15570"
  },
  {
    title: "Rate-Aware Learned Speech Compression",
    description: "This paper proposes a learning-based speech compression scheme based on a channel-aware entropy model, which enhances rate-distortion performance by replacing traditional quantizers. It utilizes multi-scale convolutions and hybrid RWKV blocks to improve the representational capacity of both encoder and decoder. Experimental results demonstrate that the proposed method achieves significant improvements in bitrate savings and acoustic quality metrics compared to existing codecs. This research finding has important implications for addressing speech compression in real-time communication and provides new insights and directions for future research.",
    date: "2025-01-21",
    tags: "Audio",
    img: "images/papers-images/img-20250121-1.png",
    link: "https://arxiv.org/abs/2501.11999"
  },
  {
    title: "Learnable Sparsification of Die-to-Die Communication via Spike-Based Encoding",
    description: "The paper proposes SNAP, a hybrid neural network architecture that combines SNNs and ANNs. To evaluate SNAP, RWKV is integrated as a representative language model architecture. Experiments show that SNAP outperforms traditional SNNs and non-spiking models, achieving up to 5.3× energy efficiency improvements and 15.2× reductions in inference latency, highlighting its potential in large-scale AI systems.",
    date: "2025-01-15",
    tags: "General",
    img: "images/papers-images/img-20250115-1.png",
    link: "https://arxiv.org/abs/2501.08645"
  },
  {
    title: "RWKV-UNet: Improving UNet with Long-Range Cooperation for Effective Medical Image Segmentation",
    description: "The paper proposes RWKV-UNet, which integrates the RWKV structure into U-Net for medical image segmentation. The IR-RWKV module enhances the ability to capture long-range dependencies, and combined with the CCM module, it improves skip connections. Experiments show that it achieves SOTA performance on multiple datasets, and its variants balance performance and efficiency.",
    date: "2025-01-14",
    tags: "Image",
    img: "images/papers-images/img-20250114-1.png",
    link: "https://arxiv.org/abs/2501.08458"
  },
  {
    title: "ChemRB: a novel generative model based on bidirectional molecular ring constraints",
    description: "The paper proposes ChemRB, a novel generative model for molecular design in drug discovery, leveraging bidirectional molecular ring constraints to address limitations in existing unidirectional encoders. By integrating the RWKV mechanism, ChemRB combines the linear computational efficiency of RNNs with the contextual awareness of Transformers, effectively capturing long-range dependencies in SMILES sequences. The model introduces two pre-training tasks—ring-level feature prediction and global-span closure prediction—to enhance molecular validity, particularly for complex ring systems. Experimental results demonstrate ChemRB's superior performance in generating valid, unique, and novel molecules, outperforming state-of-the-art models on benchmark datasets. Additionally, its application to EGFR inhibitor redesign highlights practical utility, showcasing high binding affinity and structural fidelity.",
    date: "2025-01-10",
    tags: "Sequence",
    img: "images/papers-images/img-20250110-1.png",
    link: "https://jsnu.magtech.com.cn/CN/10.15983/j.cnki.jsnu.2025005"
  },
  {
    title: "Explore Activation Sparsity in Recurrent LLMs for Energy-Efficient Neuromorphic Computing",
    description: "The paper proposes a low - cost, training - free algorithm to sparsify Recurrent LLMs' activations for energy - efficient neuromorphic computing. It takes RWKV as an example to show the effectiveness of the method. By adding thresholding functions in RWKV, the average activation sparsity is increased. Hardware simulations show significant energy savings and latency improvements, and the method can also be extended to other models.",
    date: "2025-01-09",
    tags: "General",
    img: "images/papers-images/img-20250109-1.png",
    link: "https://arxiv.org/abs/2501.16337"
  },
  {
    title: "Reducing Cross-Sensor Domain Gaps in Tactile Sensing via Few-Sample-Driven Style-to-Content Unsupervised Domain Adaptation",
    description: "The paper proposes a few-sample-driven style-to-content unsupervised domain adaptation method FSSC to reduce cross-sensor domain gaps in tactile sensing. In the design of the bottleneck layer, modules are integrated based on the RWKV architecture to extract and fuse spatio-temporal information, improving the model performance, and experiments prove its effectiveness.",
    date: "2025-01-05",
    tags: "3D/4D",
    img: "images/papers-images/img-20250105-1.png",
    link: "https://www.mdpi.com/1424-8220/25/1/256"
  },
  {
    title: "Efficient Relational Context Perception for Knowledge Graph Completion",
    description: "The paper proposes a novel method for knowledge graph completion integrating the Triple Receptance Perception (TRP) architecture and Tucker decomposition module. Inspired by Rwkv, the TRP effectively models sequential information through time and channel mixing blocks to learn dynamic embeddings. Experiments show that this method outperforms existing models.",
    date: "2024-12-31",
    tags: "Language",
    img: "images/papers-images/img-20241231-1.png",
    link: "https://arxiv.org/abs/2501.00397"
  },
  {
    title: "Injecting Explainability and Lightweight Design into Weakly Supervised Video Anomaly Detection Systems",
    description: "This paper introduces TCVADS, a system for video anomaly detection. It operates in two stages. In the first stage, it employs an enhanced RWKV module for efficient time series analysis. Through knowledge distillation and cross-modal learning, it achieves better performance than existing methods.",
    date: "2024-12-28",
    tags: "3D/4D",
    img: "images/papers-images/img-20241228-1.png",
    link: "https://arxiv.org/abs/2412.20201"
  },
  {
    title: "StyleRWKV: High-Quality and High-Efficiency Style Transfer with RWKV-like Architecture",
    description: "StyleRWKV, a new style transfer method. It adopts an architecture inspired by RWKV to resolve the shortcomings of previous approaches, such as high computational complexity. By means of crucial elements like the Re-WKV attention mechanism, it accomplishes efficient and high-quality style transfer.",
    date: "2024-12-27",
    tags: "Image",
    img: "images/papers-images/img-20241227-1.png",
    link: "https://arxiv.org/abs/2412.19535"
  },
  {
    title: "L3TC: Leveraging RWKV for Learned Lossless Low-Complexity Text Compression",
    description: "L3TC, a novel text compression method. It selects RWKV for its fast decoding speed. With an outlier-aware tokenizer and high-rank reparameterization, L3TC achieves 48% bit saving vs gzip, 50× param reduction, and is the fastest learned compressor.",
    date: "2024-12-21",
    tags: "Language",
    img: "images/papers-images/img-20241221-1.png",
    link: "https://arxiv.org/abs/2412.16642"
  },
  {
    title: "A Survey of RWKV",
    description: "A collection of papers and resources related to a survey of RWKV.",
    date: "2024-12-19",
    tags: "General",
    img: "images/papers-images/img-20241219-1.png",
    link: "https://github.com/MLGroupJLU/RWKV-Survey"
    },
  {
    title: "PCF-RWKV: Product Carbon Footprint Estimation System Based on Large Language Model",
    description: "PCF-RWKV, a product carbon footprint assessment model built on the RWKV architecture, featuring stacked residual blocks and three task-specific LoRA adapters. Through Multi-Agents technology integration, the model automates LCI construction for production processes and matches them with emission factors to calculate carbon footprints, enhancing efficiency and security in enterprise carbon footprint assessment while overcoming traditional method limitations.",
    date: "2024-12-18",
    tags: "Language",
    img: "images/papers-images/img-20241218-1.png",
    link: "https://www.preprints.org/manuscript/202412.1705/v1"
  },
  {
    title: "Linear Attention Based Channel Estimation Scheme for V2X Communications",
    description: "An innovative channel estimation scheme for V2X communications. Considering the doubly selective fading and limited pilots in IEEE 802.11p standard, it introduces the RWKV network with linear attention combined with DPA. The RWKV-DPA estimator enhances performance and reduces complexity compared to existing ones.",
    date: "2024-12-13",
    tags: "Sequence",
    img: "images/papers-images/img-20241213-1.png",
    link: "https://ieeexplore.ieee.org/abstract/document/10779439"
  },
  {
    title: "Exploring Real&Synthetic Dataset and Linear Attention in Image Restoration",
    description: "RWKV-IR, a novel RWKV-based image restoration model that supports both global and local receptive fields. The model demonstrates superior performance on Urban100 x4 benchmark, achieving 0.08dB improvement over SwinIR and 0.03dB over MambaIR, showcasing RWKV-IR's advanced image restoration capabilities and fast convergence.",
    date: "2024-12-11",
    tags: "Image",
    img: "images/papers-images/img-20241211-1.png",
    link: "https://arxiv.org/abs/2412.03814"
  },
  {
    title: "Voice dialog system based on RWKV model",
    description: "This paper aims to develop an intelligent voice dialog system for the elderly. It uses the RWKV model fine-tuned by LoRA. Experimental results show it improves answer fluency and reasonableness. It has potential in elder care and future work will optimize the model.",
    date: "2024-11-28",
    tags: "Audio",
    img: "images/papers-images/img-20241128-1.png",
    link: "https://ieeexplore.ieee.org/abstract/document/10762107"
  },
  {
    title: "DFT: A Dual-branch Framework of Fluctuation and Trend for Stock Price Prediction",
    description: "A Dual-branch Framework of Fluctuation and Trend (DFT) for stock price prediction. The RWKV model is used in the DFT to model time correlations in both the fluctuation and trend branches. It combines the power of RNN and Transformer, maintaining the time sequence of input features and satisfying the causality of the input. This helps in effectively capturing short-term fluctuations and trend information from stocks while explicitly modeling temporal variations and causal correlations, leading to improved performance compared to existing methods",
    date: "2024-11-09",
    tags: "Sequence",
    img: "images/papers-images/img-20241109-1.png",
    link: "https://arxiv.org/abs/2411.06065"
  },
  {
    title: "Video RWKV: Video Action Recognition Based RWKV",
    description: "LSTM CrossRWKV (LCR) for video understanding. It uses a novel CrossRWKV gate to handle video challenges. LCR stores long-term memory and reduces redundant information. Experiments on datasets show its effectiveness, setting a new benchmark in video understanding with RWKV.",
    date: "2024-11-08",
    tags: "3D/4D",
    img: "images/papers-images/img-20241108-1.png",
    link: "https://arxiv.org/abs/2411.05636"
  },
  {
    "title": "The Evolution of RWKV: Advancements in Efficient Language Modeling",
    "description": "This survey traces how RWKV's linear attention and recurrent state evolved across architecture variants. It covers applications in language modeling, computer vision, and 3D point cloud processing, alongside open questions about training and inference efficiency.",
    "date": "2024-11-05",
    "tags": "General",
    "img": "images/papers-images/img-20241105-1.jpg",
    "link": "https://arxiv.org/abs/2411.02795"
  },
  {
    title: "From Explicit Rules to Implicit Reasoning in an Interpretable Violence Monitoring System",
    description: "RuleVM for weakly supervised violence monitoring. It uses a dual-branch structure with different designs for images and text. The implicit branch uses visual features for coarse-grained classification, and the explicit branch uses language-image alignment with YOLO-World and data mining. RWKV is used in the lightweight time-series module.",
    date: "2024-10-29",
    tags: "3D/4D",
    img: "images/papers-images/img-20241029-1.png",
    link: "https://arxiv.org/abs/2410.21991"
  },
  {
    title: "Modern Sequence Models in Context of Multi-Agent Reinforcement Learning",
    description: "MAM and MARWKV architectures inspired by MAT. Experiments show they perform comparably to MAT. MARWKV offers better inference computational efficiency, especially with more agents. RWKV is used in MARWKV for sequence modeling.",
    date: "2024-10-28",
    tags: "Sequence",
    img: "images/papers-images/img-20241028-1.png",
    link: "https://epub.jku.at/obvulihs/content/titleinfo/10580112"
  },
  {
    "title": "Towards Floating Point-Based Attention-Free LLM: Hybrid PIM with Non-Uniform Data Format and Reduced Multiplications",
    "description": "The authors apply a new floating-point format and approximate multiplication to pretrained RWKV models ranging from 169M to 3B parameters. They compare inference after numerical conversion and evaluate a processing-in-memory hardware design.",
    "date": "2024-10-27",
    "tags": "General",
    "img": "images/papers-images/img-20241027-1.jpg",
    "link": "https://doi.org/10.1145/3676536.3676776"
  },
  {
    title: "AutoGMM-RWKV: A Detecting Scheme Based on Attention Mechanisms Against Selective Forwarding Attacks in Wireless Sensor Networks",
    description: "This paper presents AutoGMM - RWKV to detect selective forwarding attacks in WSNs. It focuses on node SFRs time series. By integrating autoencoder, GMM, and K - means with RWKV, it improves detection accuracy. Simulation shows low FDR and MDR, offering a robust solution.",
    date: "2024-10-23",
    tags: "Sequence",
    img: "images/papers-images/img-20241023-1.png",
    link: "https://ieeexplore.ieee.org/abstract/document/10729884"
  },
  {
    title: "MATCC: A Novel Approach for Robust Stock Price Prediction Incorporating Market Trends and Cross-time Correlations",
    description: "MATCC, extracts market trends, decomposes stock data, and mines cross-time correlation. Experiments show MATCC outperforms previous works. It uses RWKV to model inter-temporal correlations",
    date: "2024-10-21",
    tags: "Sequence",
    img: "images/papers-images/img-20241021-1.png",
    link: "https://dl.acm.org/doi/abs/10.1145/3627673.3679715"
  },
  {
    title: "VisualRWKV-HD and UHD: Advancing High-Resolution Processing for Visual Language Models",
    description: "VisualRWKV-HD and VisualRWKV-UHD for high-resolution visual inputs in visual language models. It details techniques like lossless downsampling and image segmentation. Experiments on benchmarks show their effectiveness, with RWKV models achieving better performance in handling high-resolution tasks.",
    date: "2024-10-15",
    tags: "Image",
    img: "images/papers-images/img-20241015-1.png",
    link: "https://arxiv.org/abs/2410.11665"
  },
  {
    title: "AttnInput: Revolutionizing Pinyin Input with Context-Aware RWKV Language Models",
    description: "AttnInput, a novel approach leveraging RWKV for Pinyin IME. It integrates Pinyin into RWKV s internal state, addressing semantic discontinuity. Using a pre-training strategy, it reduces costs. Experimental results show it achieves state-of-the-art performance on abbreviated Pinyin input.",
    date: "2024-10-13",
    tags: "Language",
    img: "images/papers-images/img-20241013-1.png",
    link: "https://openreview.net/forum?id=9OxTqscUwi"
  },
  {
    title: "OccRWKV: Rethinking Efficient 3D Semantic Occupancy Prediction with Linear Complexity",
    description: "OccRWKV, an efficient 3D semantic occupancy network inspired by RWKV. It separates predictions into branches with Sem-RWKV and GeoRWKV blocks. By projecting features to BEV space and using BEV-RWKV block, it achieves real-time inference. It outperforms state-of-the-art methods on SemanticKITTI dataset",
    date: "2024-09-26",
    tags: "3D/4D",
    img: "images/papers-images/img-20240926-1.jpg",
    link: "https://www.arxiv.org/abs/2409.19987"
  },
  {
    "title": "Exploring Receptance Weighted Key Value Model for Single-Channel Speech Enhancement",
    "description": "RWKV-DCCRN combines RWKV temporal modeling with deep complex convolutions to recover speech from a noisy single-channel signal. The authors compare it with DCCRN on VoiceBank+DEMAND.",
    "date": "2024-09-21",
    "tags": "Audio",
    "img": "images/papers-images/img-20240921-1.jpg",
    "link": "https://doi.org/10.1109/icicsp62589.2024.10809073"
  },
  {
    title: "DiSHA: Dimension-Sharding Adaptation of Large Language Models with Fast Convergence and Fast Computation",
    description: "The paper proposes DiSHA, a dimension-sharding adaptation framework for efficient fine-tuning of large language models (LLMs), addressing LoRA's slow convergence by partitioning pre-trained weights into shards updated via a shared trainable matrix. DiSHA introduces Block Affine Efficient Computation (Bone) for high efficiency and Block Affine Transformation (Bat) to resolve collinear updates. Evaluations demonstrate DiSHA's superiority over LoRA variants in NLU and NLG tasks. Notably, Bone achieves higher performance on RWKV-7B and RWKV6-3B models with equal or fewer parameters, showcasing faster convergence and better generalization. The framework reduces memory and computational costs, enabling resource-efficient adaptation, particularly benefiting architectures like RWKV through optimized parameter sharing and nonlinear updates.",
    date: "2024-09-19",
    tags: "General",
    img: "images/papers-images/img-20240919-1.png",
    link: "https://arxiv.org/abs/2409.15371"
  },
  {
    title: "Multi-scale RWKV with 2-dimensional temporal convolutional network for short-term photovoltaic power forecasting",
    description: "MSRWKV-2DTCN for short-term PV power forecasting. It uses FFT to identify periodicity, combines RWKV with a multi-scale 2D TCN, and conducts experiments on real datasets. The model shows high accuracy and strong generalization capabilities.",
    date: "2024-09-06",
    tags: "Sequence",
    img: "images/papers-images/img-20240906-1.png",
    link: "https://www.sciencedirect.com/science/article/abs/pii/S0360544224028433"
  },
  {
    title: "Experimentation in Content Moderation using RWKV",
    description: "Investigates RWKV's efficacy in content moderation. It creates a novel dataset for distillation, generates responses using LLMs, and fine-tunes RWKV. The study shows RWKV can improve content moderation accuracy and efficiency, and paves the way for more efficient models.",
    date: "2024-09-05",
    tags: "Language",
    img: "images/papers-images/img-20240905-1.png",
    link: "https://arxiv.org/abs/2409.03939"
  },
  {
    title: "Temporal and Interactive Modeling for Efficient Human-Human Motion Generation",
    description: "TTIM for efficient human-human motion generation. It proposes Causal Interactive Injection, Role-Evolving Mixing, and Localized Pattern Amplification. Experiments on InterHuman show TIM's superiority, achieving state-of-the-art results with only 32% of InterGen's trainable parameters, using RWKV",
    date: "2024-08-30",
    tags: "3D/4D",
    img: "images/papers-images/img-20240830-1.png",
    link: "https://arxiv.org/abs/2408.17135"
  },
  {
    title: "OnlySportsLM: Optimizing Sports-Domain Language Models with SOTA Performance under Billion Parameter",
    description: "A small sports-domain language model. It creates the OnlySports collection (dataset, benchmark, LM). Using 600 billion tokens data, it optimizes RWKV-v6 for sports tasks, training a 196M param model. OnlySportsLM outperforms prior models and rivals larger ones in the sports domain.",
    date: "2024-08-30",
    tags: "Language",
    img: "images/papers-images/img-20240830-2.png",
    link: "https://arxiv.org/abs/2409.00286"
  },
  {
    title: "Revenge of the Fallen? Recurrent Models Match Transformers at Predicting Human Language Comprehension MetricsRevenge of the Fallen? Recurrent Models Match Transformers at Predicting Human Language Comprehension Metrics",
    description: "The paper proposes that while transformers have been dominant in natural language processing, the newly developed RWKV and Mamba recurrent models are now challenging this status. It shows that these recurrent models can perform as well as or even better than transformers in predicting human language comprehension metrics, thus opening up new discussions on the suitability of different architectures for this task.",
    date: "2024-08-26",
    tags: "General",
    img: "images/papers-images/img-20240826-1.png",
    link: "https://arxiv.org/abs/2404.19178"
  },
  {
    title: "Why Perturbing Symbolic Music is Necessary: Fitting the Distribution of Never-used Notes through a Joint Probabilistic Diffusion Model",
    description: "Music-Diff architecture, which uses a joint probabilistic diffusion model. It improves note distribution fitting and sample diversity compared to language models like RWKV-music, enhancing rhythmic and structural coherence in generated music.",
    date: "2024-08-04",
    tags: "Audio",
    img: "images/papers-images/img-20240804-1.png",
    link: "https://arxiv.org/abs/2408.01950"
  },
  {
    title: "Optimizing Robotic Manipulation with Decision-RWKV: A Recurrent Sequence Modeling Approach for Lifelong Learning",
    description: "Explores RWKV's integration with decision transformer and experience replay in robotic manipulation. It proposes the Decision-RWKV model, tests it on D4RL and D'Claw platforms, and shows its effectiveness in single-task and lifelong learning, with code open-sourced.",
    date: "2024-07-23",
    tags: "Sequence",
    img: "images/papers-images/img-20240723-1.png",
    link: "https://arxiv.org/abs/2407.16306"
  },
  {
    title: "BSBP-RWKV: Background Suppression with Boundary Preservation for Efficient Medical Image Segmentation",
    description: "BSBP-RWKV for accurate and efficient medical image segmentation. It combines the advantages of PMD and RWKV, devises DWT-PMD RWKV Block and Multi-Step Runge-Kutta convolutional Block, and proposes a novel loss function. Experiments show its superior accuracy and efficiency.",
    date: "2024-07-21",
    tags: "Image",
    img: "images/papers-images/img-20240721-1.png",
    link: "https://openreview.net/pdf?id=ULD5RCk0oo"
  },
  {
    title: "GoldFinch: High Performance RWKV/Transformer Hybrid with Linear Pre-Fill and Extreme KV-Cache Compression",
    description: "GoldFinch, a hybrid Linear Attention/Transformer model. It uses a new technique to generate a highly compressed KV-Cache. GoldFinch stacks GOLD transformer on an enhanced RWKV-6 (Finch) architecture. It shows improved performance with reduced cache size compared to Finch and Llama.",
    date: "2024-07-16",
    tags: "General",
    img: "images/papers-images/img-20240716-1.png",
    link: "https://arxiv.org/abs/2407.12077"
  },
  {
    title: "Restore-RWKV: Efficient and Effective Medical Image Restoration with RWKV",
    description: "Restore-RWKV, the first RWKV-based model for medical image restoration. It modifies RWKV's attention and token shift layers to handle 2D images, capturing global and local dependencies. Experiments show its superiority in various tasks, serving as an efficient and effective backbone.",
    date: "2024-07-14",
    tags: "Image",
    img: "images/papers-images/img-20240714-1.png",
    link: "https://arxiv.org/abs/2407.11087"
  },
  {
    "title": "Sensorimotor Attention and Language-based Regressions in Shared Latent Variables for Integrating Robot Motion Learning and LLM",
    "description": "Shared latent variables connect a robot motion model to a frozen RWKV language model. The authors include RWKV's language prediction loss in the joint training objective and evaluate the relationship between language and movement in simulation.",
    "date": "2024-07-12",
    "tags": "Sequence",
    "img": "images/papers-images/img-20240712-1.jpg",
    "link": "https://arxiv.org/abs/2407.09044"
  },
  {
    title: "Enhancing Transformer RNNs with Multiple Temporal Perspectives",
    description: "This paper introduces the concept of multiple temporal perspectives to enhance RNNs. Applied to RWKV, it enriches context understanding with minimal parameter increase. Empirical results vali date its effectiveness, showing improved performance on benchmarks while maintaining linear inference complexity.",
    date: "2024-07-11",
    tags: "General",
    img: "images/papers-images/img-20240711-1.png",
    link: "https://arxiv.org/abs/2402.02625"
  },
  {
    title: "Mamba or RWKV: Exploring High-Quality and High-Efficiency Segment Anything Model",
    description: "RWKV-SAM, an efficient segment-anything model with a mixed backbone of convolution and RWKV operation. This model achieves high accuracy and efficiency, outperforming others in benchmarks. It also trains on a combined high-quality dataset for better segmentation.",
    date: "2024-06-27",
    tags: "Image",
    img: "images/papers-images/img-20240627-1.png",
    link: "https://arxiv.org/abs/2406.19369"
  },
  {
    title: "VisualRWKV: Exploring Recurrent Neural Networks for Visual Language Models",
    description: "VisualRWKV, the first application of the linear RNN model RWKV in multimodal learning. It proposes novel mechanisms like data-dependent recurrence. Experiments show it performs competitively compared to Transformer models, with efficient computation and memory usage.",
    date: "2024-06-19",
    tags: "Image",
    img: "images/papers-images/img-20240619-1.png",
    link: "https://arxiv.org/abs/2406.13362"
  },
  {
    title: "RWKV-CLIP: A Robust Vision-Language Representation Learner",
    description: "RWKV-CLIP, the first RWKV-driven vision-language model. Experiments show RWKV-CLIP's robustness and effectiveness, achieving state-of-the-art performance in multiple downstream tasks.",
    date: "2024-06-11",
    tags: "Image",
    img: "images/papers-images/img-20240611-1.png",
    link: "https://arxiv.org/abs/2406.06973"
  },
  {
    "title": "SpikeGPT: Generative Pre-trained Language Model with Spiking Neural Networks",
    "description": "SpikeGPT incorporates RWKV time mixing into a spiking neural network for generative language modeling. The authors evaluate two model sizes up to 216M parameters and use ablations to examine the components responsible for temporal modeling.",
    "date": "2024-06",
    "tags": "Language",
    "img": "images/papers-images/img-20240621-1.jpg",
    "link": "https://openreview.net/forum?id=gcf1anBL9e"
  },
  {
    title: "PointRWKV: Efficient RWKV-Like Model for Hierarchical Point Cloud Learning",
    description: "PointRWKV, a new model with linear complexity adapted from RWKV in NLP for 3D point cloud learning. It uses modified multi-headed matrix-valued states and a dynamic attention recurrence mechanism to explore global processing capabilities and a parallel branch to encode local geometric features, outperforming other models and saving FLOPs.",
    date: "2024-05-24",
    tags: "3D/4D",
    img: "images/papers-images/img-20240524-1.png",
    link: "https://arxiv.org/abs/2405.15214"
  },
  {
    title: "Eagle and Finch: RWKV with Matrix-Valued States and Dynamic Recurrence",
    description: "Eagle (RWKV-5) and Finch (RWKV-6), improving RWKV-4. Their architectural enhancements include multiheaded matrix-valued states and dynamic recurrence. New multilingual corpus and tokenizer are introduced. Trained models show competitive performance, and all are publicly released.",
    date: "2024-04-08",
    tags: "General",
    img: "images/papers-images/img-20240408-1.png",
    link: "https://arxiv.org/abs/2404.05892"
  },
  {
    title: "Diffusion-RWKV: Scaling RWKV-Like Architectures for Diffusion Models",
    description: "Diffusion-RWKV, an architecture adapting RWKV for diffusion models in image generation. It handles long-range hidden states linearly, showing comparable performance to Transformers but with lower complexity, thus being a promising alternative in this field.",
    date: "2024-04-06",
    tags: "Image",
    img: "images/papers-images/img-20240406-1.png",
    link: "https://arxiv.org/abs/2404.04478"
  },
  {
    title: "Onboard deep lossless and near-lossless predictive coding of hyperspectral images with line-based attention",
    description: "Deep learning in spacecraft hyperspectral image compression was challenging. This paper designs LineRWKV, a predictive neural network. It uses a novel hybrid operation, combines Transformers & RNNs. LineRWKV outperforms CCSDS-123.0-B-2 in compression and shows good throughput on a 7W system.",
    date: "2024-03-26",
    tags: "Image",
    img: "images/papers-images/img-20240326-1.png",
    link: "https://arxiv.org/abs/2403.17677"
  },
  {
    title: "Vision-RWKV: Efficient and Scalable Visual Perception with RWKV-Like Architectures",
    description: "Vision-RWKV, an adaptation of the RWKV model for vision tasks. It offers efficient handling of sparse inputs and strong global processing, with reduced spatial aggregation complexity. VRWKV outperforms ViT in image classification and shows advantages in dense prediction tasks, being a promising alternative for visual perception.",
    date: "2024-03-07",
    tags: "Image",
    img: "images/papers-images/img-20240307-1.png",
    link: "https://arxiv.org/abs/2403.02308"
  },
  {
    "title": "RNN-Based Multiple Instance Learning for the Classification of Histopathology Whole Slide Images",
    "description": "The authors adapt RWKV sequence mixing to mix instances across a whole-slide image, aggregating features from large numbers of pathology image patches. They compare slide-level classification performance on two datasets.",
    "date": "2024-03-06",
    "tags": "Image",
    "img": "images/papers-images/img-20240306-1.jpg",
    "link": "https://link.springer.com/chapter/10.1007/978-981-97-1335-6_29"
  },
  {
    title: "TLS-RWKV: Real-Time Online Action Detection with Temporal Label Smoothing",
  description: "TLS-RWKV for online action detection. It utilizes the RWKV model with temporal label smoothing. Experiments on THUMOS'14 and TVSeries datasets show state-of-the-art performance and high efficiency, making it suitable for real-time applications and resource-constrained devices.",
    date: "2024-02-19",
    tags: "3D/4D",
    img: "images/papers-images/img-20240219-1.png",
    link: "https://link.springer.com/article/10.1007/s11063-024-11540-0"
  },
  {
    title: "SDiT: Spiking Diffusion Model with Transformer",
    description: "Spiking Diffusion Transformer (SDiT), a novel SNN diffusion model. It uses RWKV for efficient self-attention. SDiT aims to provide a baseline for SNN generative models and shows competitiveness on multiple datasets, generating high-quality images with lower cost and shorter sampling time.",
    date: "2024-02-18",
    tags: "Image",
    img: "images/papers-images/img-20240218-1.png",
    link: "https://arxiv.org/abs/2402.11588"
  },
  {
    title: "RWKV-TS: Beyond Traditional Recurrent Neural Network for Time Series Tasks",
    description: "Traditional RNNs have declined in time series tasks. This paper presents RWKV-TS, an efficient RNN-based model. It has O(L) complexity, captures long-term info well, and is computationally efficient. RWKV-TS shows competitive performance with reduced latency and memory use in various tasks.",
    date: "2024-01-17",
    tags: "Sequence",
    img: "images/papers-images/img-20240117-1.png",
    link: "https://arxiv.org/abs/2401.09093"
  },
  {
    title: "Advancing VAD Systems Based on Multi-Task Learning with Improved Model Structures",
    description: "Semantic VAD systems based on multi-task learning with improved models (RWKV for real-time, SAN-M for offline) to address issues in traditional binary VAD. Evaluations show significant improvements in CER, DCF, and NRR metrics compared to DFSMN-based systems.",
    date: "2023-12-19",
    tags: "Audio",
    img: "images/papers-images/img-20231219-1.png",
    link: "https://arxiv.org/abs/2312.14860"
  },
  {
    "title": "An Approach to Mongolian Neural Machine Translation Based on RWKV Language Model and Contrastive Learning",
    "description": "The authors use RWKV as the language model backbone for low-resource translation between Mongolian and Chinese. They train with contrastive learning and perturbations and evaluate translation quality.",
    "date": "2023-11-26",
    "tags": "Language",
    "img": "images/papers-images/img-20231126-1.jpg",
    "link": "https://link.springer.com/chapter/10.1007/978-981-99-8132-8_25"
  },
  {
    title: "RWKV-based Encoder-Decoder Model for Code Completion",
    description: "An RWKV-based encoder-decoder model for code completion. It aims to address challenges in this area. The model shows good performance and has potential for improving code generation efficiency, but more research is needed for wider application and optimization.",
    date: "2023-11-17",
    tags: "Language",
    img: "images/papers-images/img-20231117-1.png",
    link: "https://ieeexplore.ieee.org/abstract/document/10442108"
  },
  {
    "title": "ProSG: Using Prompt Synthetic Gradients to Alleviate Prompt Forgetting of RNN-like Language Models",
    "description": "ProSG uses synthetic gradients to help recurrent language models retain early instructions during generation. On the MuSI multistage instruction dataset, adding ProSG to the same RWKV-4-0.4B model raised accuracy from 69.8% to 76.1%.",
    "date": "2023-11-03",
    "tags": "Language",
    "img": "images/papers-images/img-20231103-1.jpg",
    "link": "https://arxiv.org/abs/2311.01981"
  },
  {
    title: "RWKV: A Linear Attention Mechanism for Temperature and Humidity Compensation for Gas Sensors",
    description: "A novel methodology for a PANI-CeO2 ammonia gas sensor to address temperature and humidity compensation. It uses the RWKV network with a Linear attention mechanism. The process has three stages. The method shows high predictive accuracy, with low mean absolute and relative errors.",
    date: "2023-10-25",
    tags: "Sequence",
    img: "images/papers-images/img-20231025-1.png",
    link: "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4612708"
  },
  {
    "title": "A Code Completion Model based RWKV with Bimodal Pretraining",
    "description": "RWKVCC pretrains RWKV on both code tokens and abstract syntax trees so it can learn from source text and program structure. The authors evaluate code completion using accuracy, exact match, and edit similarity.",
    "date": "2023-10-04",
    "tags": "Language",
    "img": "images/papers-images/img-20231004-1.jpg",
    "link": "https://www.researchsquare.com/article/rs-3387525/v1"
  },
  {
    title: "Exploring RWKV for Memory Efficient and Low Latency Streaming ASR",
    description: "Applying RWKV, a linear attention transformer variant, to streaming ASR. It combines transformer performance and RNN inference efficiency. Experiments show RWKV-Transducer and RWKV-Boundary-Aware-Transducer achieve good accuracy with minimal latency and memory cost.",
    date: "2023-09-26",
    tags: "Audio",
    img: "images/papers-images/img-20230926-1.png",
    link: "https://arxiv.org/abs/2309.14758"
  },
  {
    title: "RWKV: Reinventing RNNs for the Transformer Era",
    description: "RWKV, a novel model architecture. It combines the efficient parallelizable training of transformers with the efficient inference of RNNs. RWKV uses a linear attention mechanism, scales to 14 billion parameters, and performs comparably to similar-sized transformers, advancing sequence processing tasks.",
    date: "2023-05-22",
    tags: "General",
    img: "images/papers-images/img-20230522-1.png",
    link: "https://arxiv.org/abs/2305.13048"
  },
];

let currentProjects = allProjects;
let currentPage = 1;
const itemsPerPage = 4;

function filterProjects(category, element) {
  document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.classList.remove("bg-blue-500", "text-white", "hover:bg-blue-600");
    btn.classList.add("bg-gray-100", "text-gray-700", "hover:bg-gray-200");
  });

  element.classList.add("bg-blue-500", "text-white");
  element.classList.remove("bg-gray-100", "text-gray-700", "hover:bg-gray-200");
  element.classList.add("hover:bg-blue-600");

  currentProjects =
    category === "ALL"
      ? allProjects
      : allProjects.filter((project) => project.tags.includes(category));
  currentPage = 1;
  displayProjects();
  renderPagination();
  updateTotalCount();
}

function displayProjects() {
  const projectGrid = document.getElementById("projectGrid");
  projectGrid.innerHTML = "";

  const start = (currentPage - 1) * itemsPerPage;
  const end = start + itemsPerPage;
  const projectsToDisplay = currentProjects.slice(start, end);

  projectsToDisplay.forEach((project) => {
    const projectLink = document.createElement("a");
    projectLink.href = project.link;
    projectLink.target = "_blank";
    const gridItem = project.journal ? document.createElement("div") : projectLink;
    gridItem.className =
      "block transform transition-transform duration-200 hover:scale-105 h-[420px]";

    const projectCard = document.createElement("div");
    projectCard.className =
      "bg-white rounded-lg overflow-hidden shadow border border-gray-200 h-full flex flex-col";

    projectCard.innerHTML = `
      <div class="relative w-full h-48 bg-gray-100 flex items-center justify-center overflow-hidden flex-shrink-0">
        <img src="${project.img}" alt="Project Image" class="w-full h-full object-cover transition-transform duration-200 ease-in-out hover:scale-105">
      </div>
      <div class="p-4 flex flex-col flex-grow">
        <h3 class="text-lg font-semibold text-gray-800 mb-2 project-card-title line-clamp-2" title="${project.title}">
          ${project.title}
        </h3>
        <p class="text-gray-600 text-sm leading-snug mb-4 project-card-description line-clamp-4 flex-grow">${project.description}</p>
        <div class="flex items-center justify-between mt-auto">
          <div class="text-gray-500 text-xs">#${project.tags}</div>
          <div class="text-gray-500 text-xs">${project.date}</div>
        </div>
      </div>
    `;

    projectLink.appendChild(projectCard);
    if (project.journal) {
      gridItem.classList.add("relative");
      projectLink.className = "block h-full";
      projectLink.setAttribute("aria-label", project.title);
      const journalLink = document.createElement("a");
      journalLink.href = project.journal.link;
      journalLink.target = "_blank";
      journalLink.rel = "noopener noreferrer";
      journalLink.textContent = project.journal.name;
      journalLink.setAttribute("aria-label", `Read ${project.title} in ${project.journal.name}`);
      journalLink.className = "absolute bottom-4 left-1/2 transform -translate-x-1/2 text-xs text-blue-600 underline";
      gridItem.append(projectLink, journalLink);
    }
    projectGrid.appendChild(gridItem);
  });
}

function renderPagination() {
  const pagination = document.getElementById("pagination");
  pagination.innerHTML = "";
  const totalPages = Math.ceil(currentProjects.length / itemsPerPage);

  if (totalPages <= 1) {
    pagination.style.display = "none";
    return;
  } else {
    pagination.style.display = "flex";
  }

  const prevButton = document.createElement("button");
  prevButton.className = `px-2 py-1 text-gray-600 ${currentPage === 1 ? "opacity-50 cursor-not-allowed" : ""
    }`;
  prevButton.innerHTML = "&lt;";
  prevButton.onclick = () => {
    if (currentPage > 1) goToPage(currentPage - 1);
  };
  pagination.appendChild(prevButton);

  for (let i = 1; i <= totalPages; i++) {
    const pageButton = document.createElement("button");
    pageButton.className = `px-3 py-1 rounded border ${i === currentPage ? "bg-blue-500 text-white" : "bg-gray-200 text-gray-700"
      }`;
    pageButton.innerText = i;
    pageButton.onclick = () => goToPage(i);
    pagination.appendChild(pageButton);
  }

  const nextButton = document.createElement("button");
  nextButton.className = `px-2 py-1 text-gray-600 ${currentPage === totalPages ? "opacity-50 cursor-not-allowed" : ""
    }`;
  nextButton.innerHTML = "&gt;";
  nextButton.onclick = () => {
    if (currentPage < totalPages) goToPage(currentPage + 1);
  };
  pagination.appendChild(nextButton);
}

function goToPage(page) {
  currentPage = page;
  displayProjects();
  renderPagination();
}

function updateTotalCount() {
  const totalCount = document.getElementById("totalCount");
  totalCount.innerText = ``; //Total ${currentProjects.length} papers.`;

  if (currentProjects.length <= 4) {
    totalCount.style.display = "none";
  }
}

filterProjects("ALL", document.querySelector(".filter-btn"));
