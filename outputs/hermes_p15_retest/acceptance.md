# P15 修复后真实双路复验 · real13

仅 E001、T012 各执行一次，复用 0，峰值并发 2。采集耗时 36.396 秒，不含启动与预检。两条归档提交成功，样本池与提交清单一致。P12 执行验收 failed，质量决策 pause。两条均未验证完整正片，成功训练轨迹 0 条。

## E001 · 1905 电影网《让子弹飞》

上轮 offer_unverified，本轮 partial_free。两次播放器局部提示均显示免费前 5 分钟、升级会员观看全片。主视频同源，时长均为 300 秒，进度 4.275 → 6.280 秒，解码帧 105 → 155。工具回执 verified=false、access=partial_free。归档复核 verified_preview 为真。已核实负例池仅含 E001 一条。

## T012 · 腾讯视频《功夫》

仅调用 inspect，没有触发上次的错误搜索。4 次轮询合计等待 10.133 秒，页面标题由腾讯视频更新为《功夫》普通话版。最终主文档含 0 个 video、3 个 iframe，未获取媒体采样。会员推广和选集时长无法证明试看，记录为 offer_unverified，分支 unresolved，未入负例池。下一步可检查播放器挂载位置及加载完成条件。现有证据不能确定播放器位于 iframe 内。

[批次验收](batch_check.json) · [时间记录](times.json) · [E001](real13/E001__13ca9782.json) · [T012](real13/T012__680f0e03.json) · [负例池](real13/negative.jsonl)
