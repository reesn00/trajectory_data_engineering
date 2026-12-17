# P15.1 播放器初始化诊断与恢复

腾讯视频 v.qq.com/x/cover/ 直达页的主播放器可见时，主视频选择限于 #main-player 内。记录主容器视频数量、预播放占位层和可见且与主容器重叠的 iframe。该检查不读取跨域文档。按阶段写入 execution.events，每个连续等待阶段最多轮询 5 次，受整体等待预算和截止时间约束。

|观察阶段|超时归因|
|---|---|
|page_loading 页面标题或基础结构加载中|player_load_timeout|
|player_empty 主容器内没有视频|player_not_mounted|
|frame_pending 存在与播放器重叠的可见 iframe，未取得主视频|player_frame_unverified|
|media_pending 有视频但源、时长或就绪状态不足，或有媒体错误|media_not_ready|
|media_ready 可进入媒体跟踪|仍需 verify 取证|

仅首步 inspect 可对持续空置的播放器执行一次同标签原 URL 重载。片名必须匹配，页面无视频，不存在已知广告、访问拦截或明确付费门禁，还需有剩余预算。重载使用 browser_navigate，核对标签、完整 URL、文档标识和目标标题。重载耗时计入等待统计，初始化失败保留 unresolved。浏览器插件未提供站点控制台错误流，运行时不推断 ret:5001。

### T012 浏览器级实测

使用 Hermes Camofox 插件调用 PlayerSession，未调用模型，未采集 E001，未写入训练或负例池。13 次轮询，等待统计 37.354 秒，触发 1 次同页重载。重载前播放器为空，重载后通用标题阶段短暂出现 2 个视频元素，片名确认后再次为空。最终主文档有 5 个 iframe，未观察到与播放器重叠的可见 iframe。最终记录 player_not_mounted，指结束时未挂载媒体。无连续播放证据，尚未恢复播放。

会话关闭时 Camofox 存储状态持久化报告 Network.setRequestInterception 的 bypassServiceWorker 参数不受当前协议支持。该告警出现在本次取证之后，未验证跨会话持久化，不据此归因播放器失败。

16 项初始化专项测试通过。全量 5920 项通过、59 项跳过、2 项失败、134 项错误，失败与错误用例集合和 P15 修复后基线相同。

[实测事件](player.json) · [测试日志](suite.log)
