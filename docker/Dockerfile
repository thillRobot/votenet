ARG PYTORCH="2.14.1"
ARG CUDA="12.6"
ARG CUDNN="9"

FROM pytorch/pytorch:${PYTORCH}-cuda${CUDA}-cudnn${CUDNN}-devel

ENV TORCH_CUDA_ARCH_LIST="6.0 6.1 7.0 7.5 8.0 8.6 8.9 9.0"
ENV TORCH_NVCC_FLAGS="-Xfatbin -compress-all"

ENV NVIDIA_VISIBLE_DEVICES \
    ${NVIDIA_VISIBLE_DEVICES:-all}
ENV NVIDIA_DRIVER_CAPABILITIES \
    ${NVIDIA_DRIVER_CAPABILITIES:+$NVIDIA_DRIVER_CAPABILITIES,}graphics,compute,utility

ENV VN_WS=/home/votenet_ws
RUN mkdir -p $VN_WS 

RUN apt update && apt upgrade -y && apt install -y vim git curl wget unzip
RUN apt install -y build-essential ninja-build cmake libopenblas-dev xterm xauth openssh-server tmux
# X11/OpenGL libs so open3d, opencv and matplotlib windows can show on the host display
# libusb is needed by open3d
RUN apt install -y libusb-1.0-0
RUN apt install -y libgl1 libglx-mesa0 libegl1 libglib2.0-0t64 libgomp1 libx11-6 libxext6 libxrender1 libsm6 libxkbcommon-x11-0 mesa-utils

# use the base image's python (the one that already has torch); don't reinstall torch
ENV PIP_BREAK_SYSTEM_PACKAGES=1
RUN python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
# apt already installed some python packages (e.g. blinker) that pip can't uninstall; install pip's copy over them
RUN python -m pip install --ignore-installed blinker
RUN python -m pip install --upgrade pip && python -m pip install wheel numpy matplotlib pandas test-common Pillow open3d h5py
RUN python -m pip install opencv-python plyfile trimesh==2.35.39
# networkx 2.2 fails on python 3.10+ (collections.Mapping); old trimesh needs patches for numpy 2 / networkx 2.4+
RUN python -m pip install 'networkx>=2.6,<3.5'
RUN T=$(python -c "import trimesh,os;print(os.path.dirname(trimesh.__file__))") && \
    grep -rl '\.tostring(' $T --include=*.py | xargs -r sed -i 's/\.tostring(/.tobytes(/g' && \
    grep -rl '\.node\[' $T --include=*.py | xargs -r sed -i 's/\.node\[/._node[/g' && \
    sed -i 's/self\.transforms\.node$/self.transforms._node/' $T/scene/transforms.py
#RUN pip install tensorflow # runtime issues, check on this or just skip it

# Claude Code CLI (native installer; no Node needed)
RUN curl -fsSL https://claude.ai/install.sh | bash
ENV PATH="/root/.local/bin:${PATH}"

RUN apt clean
RUN rm -rf /var/lib/apt/lists/*

COPY ./votenet /votenet
RUN cd /votenet/pointnet2 && python -m pip install --no-build-isolation .

# startup routine in entrypoint script
#COPY ./shared/entrypoint.sh /
#COPY ./shared/.vimrc /home/.vimrc
COPY ./shared/ /
ENTRYPOINT ["/entrypoint.sh"]

CMD ["bash"]
