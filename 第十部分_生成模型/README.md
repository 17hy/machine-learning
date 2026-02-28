# 第十部分：生成模型

> **学习时间**: 3-4周  
> **难度**: ⭐⭐⭐⭐⭐  
> **重要性**: ⭐⭐⭐⭐⭐ (AIGC的核心技术)

## 📚 本部分内容

### 10.1 生成对抗网络 (GAN)
- **基础GAN**
  - 生成器与判别器
  - 对抗训练
  - 模式坍塌
- **GAN变种**
  - DCGAN (深度卷积GAN)
  - WGAN (Wasserstein距离)
  - WGAN-GP (梯度惩罚)
  - StyleGAN/StyleGAN2/StyleGAN3
  - CycleGAN (图像翻译)
  - Pix2Pix
  - BigGAN
- **条件生成**
  - cGAN
  - 类别条件生成

### 10.2 变分自编码器 (VAE)
- 自编码器基础
- VAE原理
- 重参数化技巧
- VAE损失函数 (重构+KL散度)
- β-VAE
- VQ-VAE (向量量化)

### 10.3 扩散模型 (Diffusion Models) ⭐前沿
- **基础理论**
  - 前向扩散过程
  - 反向去噪过程
  - 训练目标
- **DDPM** (去噪扩散概率模型)
  - 马尔可夫链
  - 噪声调度
- **DDIM** (确定性采样)
- **Score-Based Models**
- **Latent Diffusion Models**
  - Stable Diffusion架构
  - CLIP文本编码器
  - VAE编码器/解码器
  - U-Net去噪网络
  - 条件生成 (文本、图像)
- **改进技术**
  - Classifier-Free Guidance
  - ControlNet (可控生成)
  - LoRA微调
  - DreamBooth (个性化生成)
  - Textual Inversion
- **视频扩散模型**
  - AnimateDiff
  - Stable Video Diffusion
  - Sora (OpenAI) ⭐

### 10.4 自回归模型
- PixelCNN/PixelRNN
- VQ-VAE-2
- DALL-E (离散VAE)

### 10.5 Flow-based Models
- Normalizing Flows
- Glow

## 🎯 学习目标

完成本部分学习后，你应该能够：

1. ✅ 理解GAN、VAE、扩散模型的原理
2. ✅ 掌握Stable Diffusion的架构和使用
3. ✅ 能够训练和微调生成模型
4. ✅ 理解不同生成模型的优缺点
5. ✅ 完成图像生成的实际项目
6. ✅ 了解最新的AIGC技术

## 📝 练习任务

- [ ] 实现基础GAN
- [ ] 训练VAE
- [ ] 使用Stable Diffusion生成图像
- [ ] LoRA微调实战
- [ ] ControlNet应用
- [ ] 个性化图像生成项目

## 🔗 前置知识

- 深度学习基础
- CNN架构
- Transformer (用于扩散模型)
- 概率论与统计

## 📖 推荐资源

### 论文
- **GAN**: Generative Adversarial Networks (Goodfellow et al., 2014)
- **VAE**: Auto-Encoding Variational Bayes (Kingma & Welling, 2013)
- **DDPM**: Denoising Diffusion Probabilistic Models (Ho et al., 2020)
- **Stable Diffusion**: High-Resolution Image Synthesis with Latent Diffusion Models
- **ControlNet**: Adding Conditional Control to Text-to-Image Diffusion Models

### 教程
- Hugging Face Diffusers
- Lilian Weng's Blog on Diffusion Models
- The Annotated Diffusion Model

### 代码资源
- Stable Diffusion Web UI
- Hugging Face Diffusers
- PyTorch GAN库

## ⏱️ 学习计划

- **Week 1**: GAN基础与变种 (10.1)
- **Week 2**: VAE与自编码器 (10.2)
- **Week 3**: 扩散模型理论 (10.3)
- **Week 4**: Stable Diffusion实战 (10.3)

## 🚀 开始学习

按顺序学习以下内容：
1. [10.1_生成对抗网络.md](10.1_生成对抗网络.md)
2. [10.2_变分自编码器.md](10.2_变分自编码器.md)
3. [10.3_扩散模型.md](10.3_扩散模型.md)
4. [10.4_自回归模型.md](10.4_自回归模型.md)
5. [10.5_Flow模型.md](10.5_Flow模型.md)

配套练习：
- [10.1_生成对抗网络_练习.ipynb](10.1_生成对抗网络_练习.ipynb)
- [10.2_变分自编码器_练习.ipynb](10.2_变分自编码器_练习.ipynb)
- [10.3_扩散模型_练习.ipynb](10.3_扩散模型_练习.ipynb)
- [10.4_自回归模型_练习.ipynb](10.4_自回归模型_练习.ipynb)
- [10.5_Flow模型_练习.ipynb](10.5_Flow模型_练习.ipynb)

---

**注意**: 生成模型是当前AIGC (AI Generated Content)的核心技术，应用前景广阔！
