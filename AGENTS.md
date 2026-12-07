# 个人仓库提交规则

- 本项目的个人仓库为 `Die4U23/minerl-survive-dapg`（`origin`）。只有 GitHub 账号 `Die4U23` 可以提交、推送或合并。提交的 Author 和 Committer 均须使用 `Die4U23 <189713901+Die4U23@users.noreply.github.com>`。
- 提交前用 `git var GIT_AUTHOR_IDENT` 和 `git var GIT_COMMITTER_IDENT` 核对实际身份。推送前核对 GitHub 登录账号和 Git 使用的凭据均属于 `Die4U23`。身份不符时停止提交或推送。
- 禁止添加机器人或其他协作者，禁止使用机器人账号、自动化工作流、应用或其他账号代为提交。提交信息禁止添加 `Co-authored-by` 或其他共同署名。源码、注释和文档禁止添加机器人、AI 助手或工具的署名。
- 课程框架保留在 `upstream`，本地 `main` 跟踪 `upstream/main`。首次发布须从独立根提交建立 `publish-main`，保留课程原始 LICENSE、版权及来源说明。禁止向个人仓库推送或合并课程 Git 历史，也禁止改写课程作者的历史署名。
- 个人发布映射为 `publish-main → origin/main`。推送前检查待发布历史中的全部作者、提交者与提交信息，并核对提交文件清单，排除 MineRL wheel、运行缓存和临时世界。提交和推送分别按用户授权执行。
