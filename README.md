# LongCat-Image-diffusers
LongCat-Image的diffusers版本

目前仅支持Edit版本

一键包详见 [bilibili@十字鱼](https://space.bilibili.com/893892)

## 使用需求
显存大于12G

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
modelscope download --model Gluttony10/LongCat-Image-Edit-diffusers --local_dir ./models/LongCat-Image-Edit-diffusers
```
## 开始运行
```
python glut.py
```
## 参考项目
https://github.com/meituan-longcat/LongCat-Image
