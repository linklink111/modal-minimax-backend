cat << 'EOF' > /root/start_worker.sh
#!/bin/bash
source /root/.env_minimax
cd /root
nohup python -u /root/hy_minimax_worker.py > /root/worker.log 2>&1 &
EOF

chmod +x /root/start_worker.sh

# 添加到系统开机自启（无需重复添加）
(crontab -l 2>/dev/null | grep -v "start_worker.sh"; echo "@reboot /bin/bash /root/start_worker.sh") | crontab -