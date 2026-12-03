# 第三方组件

依赖由初始化脚本在使用者设备安装，FFmpeg/ASR权重不随包分发。FFmpeg可由系统提供或static-ffmpeg下载，按各自许可使用。ASR使用faster-whisper与公开Whisper模型，不上传用户音频；项目来源：https://github.com/SYSTRAN/faster-whisper 。

包内 `assets/fonts/LiberationSans-Bold.ttf` 是Liberation Fonts 2.1.5未经修改的字体，采用SIL Open Font License 1.1；完整版权与许可见 `assets/fonts/LICENSE-Liberation.txt`。来源：https://github.com/liberationfonts/liberation-fonts/releases/tag/2.1.5 。

yesnap图片与竞品识别源帧由用户提供。本包不授予额外商标、图片、人物或原视频权利。竞品参考仅用于识别及排除，不作为品牌背书或生成的目标产品。

v6.0.0不再分发旧的vendor/reverse反推组件；旧包中的许可随旧版备份保留。
