# conda 配置
cat << EOF > ~/.condarc
pkgs_dirs: 
  - /mnt/workspace/${USER_NAME}/conda_env/pkgs
envs_dirs: 
  - /mnt/workspace/${USER_NAME}/conda_env/envs
solver: libmamba
show_channel_urls: true
auto_activate_base: true
channels:
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/pytorch/
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free/
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/
EOF

安东哥是这样配的，但实际上我的conda pkgs_dirs: /mnt/xlab-nas-wm/gaozhe.gz/conda_pkgs/
我的conda envs_dirs: /mnt/xlab-nas-wm/gaozhe.gz/conda_envs/

你给我写份bashrc