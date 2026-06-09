# 在 Nebula Notebook 上跑 Flask 前端

## 核心问题

Notebook 通过反向代理暴露端口，实际 URL 带前缀：

```
https://nebula-notebook2.alibaba-inc.com/notebook-{id}-code/proxy/{port}/
```

Flask 应用里如果写死绝对路径 `/api/data`、`/video/xxx`，浏览器会请求到 `https://nebula.../api/data`，跳过 proxy 前缀，全部 404。

## 解决方案

前端 JS 里加一行自动检测 base URL：

```javascript
const BASE = location.pathname.replace(/\/$/, '');
```

所有请求都拼上 `BASE`：

```javascript
// fetch
fetch(BASE + '/api/data')

// video/image src
`<video src="${BASE}/video/${path}"></video>`
`<img src="${BASE}/first_frame/${id}">`
```

不同环境下自动适配：

| 环境 | `location.pathname` | `BASE` | 实际请求 |
|------|---------------------|--------|----------|
| 本地 `localhost:7860/` | `/` | `` | `/api/data` |
| Notebook proxy | `/notebook-xxx/proxy/7860/` | `/notebook-xxx/proxy/7860` | `/notebook-xxx/proxy/7860/api/data` |

零配置，不需要额外参数。

## 视频播放

Flask `send_file` 要加 `conditional=True`，否则 HTML5 `<video>` 的 Range 请求不工作，视频无法播放/拖动：

```python
return send_file(path, mimetype="video/mp4", conditional=True)
```

## 数据加载

Notebook 环境 NAS 读取可能慢，两个优化：

1. **启动时预加载并缓存** — 不要每次请求都读文件
2. **数据内嵌到 HTML** — 省掉额外的 API 请求，避免 proxy 下 fetch 失败导致页面空白

```python
@app.route("/")
def index():
    data_json = json.dumps(cached_data, ensure_ascii=True)
    return HTML_PAGE.replace('"__PLACEHOLDER__"', data_json)
```

JS 端判断：内嵌数据可用就直接用，否则 fallback 到 fetch：

```javascript
let DATA = "__PLACEHOLDER__";  // 被 Python 替换为实际 JSON 对象

async function init() {
  if (typeof DATA === 'string') {
    // 内嵌替换没生效，fallback
    const resp = await fetch(BASE + '/api/data');
    DATA = await resp.json();
  }
  // ...
}
```

## 调试

加一个 `/api/debug` 端点，返回路径信息，出问题时直接访问排查：

```python
@app.route("/api/debug")
def api_debug():
    return jsonify({
        "project_root": str(PROJECT_ROOT),
        "results_dir_exists": RESULTS_DIR.exists(),
        # ...
    })
```

## 启动

```bash
# 默认自动检测项目根目录
python scripts_gaozhe/case_viewer.py --port 7860

# 手动指定（NAS 挂载路径不同时）
python scripts_gaozhe/case_viewer.py --port 7860 --project-root /mnt/xxx/project
```

## Checklist

- [ ] 所有 URL 用 `BASE +` 拼接，不写死绝对路径
- [ ] `send_file` 加 `conditional=True`
- [ ] 数据预加载 + 缓存
- [ ] JS 里 fetch 加 try-catch，失败时显示错误信息
- [ ] 加 `/api/debug` 端点方便排查
