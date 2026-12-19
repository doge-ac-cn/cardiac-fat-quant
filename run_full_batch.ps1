# EAT 批量分析一键启动 (全量 195 例)
# 断点续跑: 中断后重新运行本脚本即可, 已完成的病例自动跳过
$env:PYTHONIOENCODING = "utf-8"
$py = "C:\Users\doge\AppData\Local\Programs\Python\Python310\python.exe"

# 先自检
& $py -I -m eat_pipeline.cli doctor

# 全量批处理: 输入 F:\EAT待分析, 输出 D:\EAT结果
& $py -I -m eat_pipeline.cli run "F:\EAT待分析" -o "D:\EAT结果" --processes 2