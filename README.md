# Project Repository for CAI - Watchdogs

# VM Instructions

VM Runs Vagrant-VirtualBox

## Prerequisites

- VirtualBox
- Vagrant

## Usage

```bash
cd vm
vagrant up
vagrant ssh
```

Inside the VM:

- llama.cpp is built at `~/llama.cpp/build`
- a Python venv with `numpy`, `gguf`, `huggingface_hub` is active by default

Take a snapshot once provisioning finishes so you can always revert after an experiment:

```bash
vagrant snapshot save clean
```
After testing:

```bash
vagrant snapshot restore clean
```

To tear down the VM entirely:

```bash
vagrant destroy
```