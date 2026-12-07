# Project Repository for CAI - Watchdogs

What do bit flips in a quantized LLM's weights do to it, and how could a watchdog notice?

For a source-linked guide to recorded test runs, metrics, and interpretation limits, see the [test results knowledge base](knowledge-base/README.md).

| folder | what's in it |
|---|---|
| `sim/` | the simulation framework `cdogsim`: every experiment is one YAML file ([sim/README.md](sim/README.md)) |
| `vm/` | the Debian 13 VM the simulations run in, one size per machine profile |
| `report/` | the report (LaTeX) |
| `references/` | papers the report cites |
| `archive/code-v1/` | the first bit-flip scripts (Ollama) and their results, frozen - `sim/` now runs every experiment they did ([archive/code-v1/README.md](archive/code-v1/README.md)) |
| `archive/sim-v1/` | the frozen Q4_K harness behind EXP-0/EXP-1, with its results |

## Quickstart

Simulations run in a Debian 13 VM, the same on Windows and Linux hosts. Requirements: Vagrant 2.4.9, VirtualBox 7.2, about 6 GB of free disk, and 6 GB of free RAM for the `standard` VM (a 12–16 GB host is comfortable).

**Windows host**
1. Install [VirtualBox 7.2](https://www.virtualbox.org/wiki/Downloads) and [Vagrant 2.4.9](https://developer.hashicorp.com/vagrant/install).
2. If WSL2, Docker Desktop or Hyper-V is on: turn on the *Windows Hypervisor Platform* feature once, in an admin PowerShell, then reboot:
   `Enable-WindowsOptionalFeature -Online -FeatureName HypervisorPlatform`
3. Clone the repo anywhere. `.gitattributes` keeps the shell scripts' line endings right.

**Linux host (Ubuntu/Debian)**
1. Install VirtualBox 7.2 and Vagrant:
   ```bash
   wget -O - https://apt.releases.hashicorp.com/gpg | sudo gpg --dearmor -o /usr/share/keyrings/hashicorp-archive-keyring.gpg
   echo "deb [signed-by=/usr/share/keyrings/hashicorp-archive-keyring.gpg] https://apt.releases.hashicorp.com $(lsb_release -cs) main" | sudo tee /etc/apt/sources.list.d/hashicorp.list
   sudo apt update && sudo apt install vagrant
   ```
2. Or use KVM instead of VirtualBox (the two can't run VMs at the same time): `vagrant plugin install vagrant-libvirt`, then add `--provider=libvirt` to the first `vagrant up`.

**Then, on either host:**

```bash
cd vm
vagrant up                          # builds the `standard` VM (4 cores, 6 GB); the first time takes ~15 min and ends with `cdogsim doctor`
vagrant ssh                         # opens a shell in /cdog (this repository), with `cdogsim` on the PATH
cdogsim run smoke --new             # a few minutes: the whole pipeline on a 0.5B model (--new: don't resume the committed run)
cdogsim report smoke                # then read sim/results/smoke/<run>/summary.md
```

From there, [sim/README.md](sim/README.md) says how to run the other experiments, make new ones, and read the results.

## The VM

- **Other sizes:** `vagrant up low` or `vagrant up tiny`, then `vagrant ssh low`. The sizes are in `sim/configs/profiles/`: `standard` 4 cores / 6 GB, `low` 2 / 3 GB, `tiny` 1 / 1 GB (smoke runs only).
- **One command from the host:** `vagrant ssh -c "cdogsim doctor"` (add the VM's name for `low` or `tiny`).
- **What's where:** the repository is shared at `/cdog`, so results land in the host's checkout. llama.cpp, models and scratch copies stay on the VM's disk (`~/.cache/cdogsim`).
- **Long runs on a Windows host with Hyper-V on** can freeze the VM. Watch progress from the host and resume after a power-cycle: [Long runs](sim/docs/running.md#long-runs).
- **The old VM** (`cdog-sandbox`, with Ollama) is replaced: run `vagrant destroy` in `vm/` on an older checkout first. The new VM has no Ollama, so `archive/code-v1/`'s scripts don't run in it; models are downloaded by sha256 (`cdogsim fetch`).
- **Tested** on a Windows 11 host (VirtualBox on Hyper-V) and with libvirt/KVM in WSL2. VirtualBox on a Linux host isn't tested yet.

Stop the VM with `vagrant halt`, and delete it with `vagrant destroy`.
