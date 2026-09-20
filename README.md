# Project Repository for CAI - Watchdogs

# VM Instructions

VM Runs Vagrant-VirtualBox

## Prerequisites

- VirtualBox
- Vagrant

Ubuntu/Debian one-liner for vagrant:
```bash
wget -O - https://apt.releases.hashicorp.com/gpg | sudo gpg --dearmor -o /usr/share/keyrings/hashicorp-archive-keyring.gpg
echo "deb [signed-by=/usr/share/keyrings/hashicorp-archive-keyring.gpg] https://apt.releases.hashicorp.com $(lsb_release -cs) main" | sudo tee /etc/apt/sources.list.d/hashicorp.list
sudo apt update && sudo apt install vagrant
```

## Usage

```bash
cd vm
vagrant up
vagrant ssh
```

Inside the VM:

- Ollama is installed and running as a systemd service, with the `qwen3.5:0.8b` model pulled
- a Python venv with `numpy`, `gguf`, `huggingface_hub` is active by default

Take a snapshot once provisioning finishes so you can always revert after an experiment:

```bash
vagrant snapshot save clean
```
After testing:

```bash
vagrant snapshot restore clean
```
To stop the VM:

```bash
vagrant halt
```

To tear down the VM entirely:

```bash
vagrant destroy
```