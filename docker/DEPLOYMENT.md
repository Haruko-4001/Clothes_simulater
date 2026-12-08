# 私有部署

`docker/Dockerfile` 保留 300 帧 mock 入口。引擎镜像安装 engine/Newton extras，使用非 root 用户，默认启动带认证的 Newton VBD 浏览器预览。宿主需要 NVIDIA 容器运行时和兼容的显卡驱动。

```sh
docker build -f docker/Dockerfile.engine -t tryon-engine .
# 从部署环境注入 TRYON_SERVE_TOKEN
docker run --rm --gpus all -p 127.0.0.1:8000:8000 -e TRYON_SERVE_TOKEN tryon-engine
```

浏览器的 HTTP Basic 用户名为 `tryon`，密码为部署环境提供的 token。从可信内网或 TLS 反代访问。用 `/api/config` 核对实际后端。健康检查 `GET /healthz` 匿名返回 204，仅表示 HTTP 进程可达。首帧是否可读由认证后的 `GET /api/frame.jpg` 判断。

## Gunicorn 和 nginx

Linux 部署环境可单独提供 Gunicorn，作为平台组件。进入项目根目录，通过进程管理器注入 `TRYON_SERVE_TOKEN`，运行以下命令。Gunicorn 使用一个进程和多个线程，每个进程只有一个共享试衣会话。线程数应为长连接之外的上传、状态与诊断请求保留容量。

```sh
gunicorn --config docker/gunicorn.conf.py
```

下面是 nginx `http` 块内的配置片段。替换域名和证书路径，将 Gunicorn 的绑定保留在 loopback。代理限速和连接数按部署容量调整。

```nginx
limit_req_zone $binary_remote_addr zone=tryon_rate:10m rate=10r/s;
limit_conn_zone $binary_remote_addr zone=tryon_conn:10m;
server {
    listen 443 ssl;
    server_name tryon.example.com;
    ssl_certificate /path/to/fullchain.pem;
    ssl_certificate_key /path/to/privkey.pem;
    client_max_body_size 16m;

    location / {
        limit_req zone=tryon_rate burst=20 nodelay;
        limit_conn tryon_conn 8;
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Authorization $http_authorization;
        proxy_buffering off;
    }
}
```
