# LongCat-Image-diffusers
LongCat-Image的diffusers优化版本

支持LongCat-Image和LongCat-Image-Edit两个模型

一键包详见 [bilibili@十字鱼](https://space.bilibili.com/893892)

## 使用需求
LongCat-Image 6G显存可用

LongCat-Image-Edit 8G显存可用

## 安装依赖
```
git clone https://github.com/gluttony-10/LongCat-Image-diffusers
cd LongCat-Image-diffusers
conda create -n LongCat python=3.12
conda activate LongCat
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```
## 下载模型
```
modelscope download --model Gluttony10/LongCat-Image-diffusers --local_dir ./models/LongCat-Image-diffusers
```
## 开始运行
```
python glut.py
```
## 参考项目
https://github.com/meituan-longcat/LongCat-Image

https://github.com/deepbeepmeep/mmgp
