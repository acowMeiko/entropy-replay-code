# 真实验证记录（2026-10-10）

目标：`/home/czhu/workplace/entropy-replay-code/`。环境：本机Ubuntu-22.04 WSL、python3、rsync；无GPU训练、无W&B初始化、无真实SSH连接。

| 检查 | 真实结果 |
|---|---|
| 模拟同步 | scripts/test_sync_project.py：14项通过 |
| 三组stage2调度 | 针对新目录复用原CPU测试夹具：10项通过 |
| Shell语法 | 新目录scripts全部.sh通过bash -n |
| Python语法 | scripts和entropy_replay全部.py通过ast.parse |
| 帮助入口 | 同步上传/回传、train、三组调度、采样、构池、数据准备、评测、模型身份入口通过 |
| 原项目冻结 | 1954个非缓存文件的路径集合与SHA-256与实施前相同 |
| 完整verl | 784文件清单及SHA-256与固定清单、原版本完全一致 |
| 注释改造 | 25个已有外部代码文件：执行AST/Shell执行行未变 |
| 本机导入路径 | find_spec('verl').origin为新目录verl/verl/__init__.py |
| 独立代码审查 | 发现备份符号链接、回传远端删除两项边界；修复并新增测试后复核通过 |

模拟测试覆盖：首次dry-run不创建目录、首次apply完整保留verl（包括源码中的.log）、覆盖备份且运行产物不删除、服务器独有源码拒绝、文件/目录冲突拒绝、嵌套运行结果回传、默认排除权重、显式包含模型、回传dry-run不创建快照、路径穿越拒绝、远端符号链接拒绝、完整verl失配拒绝、备份根符号链接拒绝、回传期间远端删除检测、项目数据/凭据/权重排除。部分情形组合在同一测试中。

可以在新目录复跑模拟测试：

```bash
cd /home/czhu/workplace/entropy-replay-code
PYTHONDONTWRITEBYTECODE=1 python3 scripts/test_sync_project.py
```

CPU测试用临时目录模拟服务器，调用本机rsync；SSH调用被替换，不会连接真实服务器。独立审查另行重跑14项全部通过。

未验收事项：真实SSH连通性、新远端目录是否存在及真实dry-run内容、真实上传后校验、服务器新目录GPU两步训练与W&B联网。它们必须在实际机器执行，不能由本记录推定成功。新目录尚未自动创建在服务器，脚本只在明确--apply时创建。

详细检查过程临时日志位于`/tmp/entropy-sync-tests-20261010.log`；该日志只包含本机模拟测试，不应当作真实服务器传输记录。
