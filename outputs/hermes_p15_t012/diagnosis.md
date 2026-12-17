# T012 腾讯视频《功夫》播放器挂载排查

仅访问 [T012 直达页](https://v.qq.com/x/cover/uiq0rxuywu508qr/o001241efrp.html)。两次独立只读观测，未运行合成任务、未登录或点击，未修改运行时代码及历史标签。

## 结论

主文档已创建播放器外壳，未观察到主视频挂载。第二次观测中播放器报告播放信息获取失败。当前应保留 unresolved，不能以 VIP 促销或选集时长判定付费试看，也没有证据表明页面失效。

## 首次观测 · Camofox 服务

时间从建页接口返回后计算。建页耗时 2.31 秒。16 次采样覆盖 60.05 秒，同一文档的 readyState 始终为 complete。

|时间（秒）|观测|
|---|---|
|0.04|通用标题，已有主播放器容器|
|4.03|标题首次匹配《功夫》普通话版|
|6.06|完整页面标题出现|
|8.06|iframe 数量增至 3|
|60.05|仍然显示预播放占位层，未发现可采样媒体|

末次主文档的 .main-player-wrapper、#main-player、#player-component 均为 786 × 442，.player__preplay-placeholder 仍在。没有发现开放式 Shadow DOM 或宽度大于 100 像素的 canvas。已观察到的 iframe 在所有采样点均为 0 × 0。反馈 iframe 可读且无视频，game.weixin.qq.com 与 video.qq.com 的两个跨域 iframe 均为 display:none，后者为 sync-cookie-iframe。未读取跨域内部内容。没有可见 iframe 承载主播放器的证据。

## 第二次观测 · 同一 Camoufox 引擎的独立 Playwright 会话

以下毫秒数从本次诊断计时开始，不能与首次观测的时间戳直接拼接。

|毫秒|资源或播放器事件|
|---|---|
|2584|vd6.l.qq.com 的 vinfo_proxy 请求返回 HTTP 200|
|2593|播放器报告 [vinfo-fetch] error: ret:5001|
|2594|VinfoDataManager 记录 backend 错误|
|2935|uniplayer 提示 tvk.open without vinfoData，计划请求 Getinfo|
|4611 至 38698|五次采样的主区域均命中 div.txp_videos_container，均无 video|

最后一次页面可见且有焦点，浏览器声明支持 MediaSource，H.264 MP4 能力探测返回 probably。这里只验证了能力声明。日志不能证明回退请求成功，不能确定 5001 的具体触发条件，也不能据此反推 real13 一定发生相同错误。

## 建议的加载判据

1. 将 document.readyState、目标标题、播放器外壳分别记为页面加载阶段。保留同页只读约束。
2. 以可见主视频挂载、有媒体源、readyState ≥ 2、无媒体错误作为可采样条件。只有可见且与主播放器区域重合的 iframe 才值得进一步检查。
3. 占位层长期存在且无媒体时记录播放器未挂载。若本次有播放信息失败事件则附加诊断，避免由页面会员推广推断付费门禁。保持等待总预算。
4. 将同源两次进度、解码帧和播放器局部权益提示留给最终验收。媒体尚未挂载时不进入正负训练池。

[首次采样时间线](timeline.json) · [第二次观测日志](diagnostic.json) · [历史 real13 轨迹](../hermes_p15_retest/real13/T012__680f0e03.json)
