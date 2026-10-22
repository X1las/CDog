#!/usr/bin/env bash
# Sets up a project VM. Runs as root on the first `vagrant up`, and again on `vagrant provision`
# (safe to re-run: finished steps are skipped). Argument: the machine profile it was built with.
#
# Installs: a few system packages; a Python venv on the VM disk (~/venv) with cdogsim from the
# shared repo; then `cdogsim fetch` gets the pinned llama.cpp, the datasets and the smoke model.
set -euo pipefail
PROFILE=$1
export DEBIAN_FRONTEND=noninteractive

apt-get update -qq
apt-get install -y -qq --no-install-recommends python3 python3-venv git libgomp1 ca-certificates > /dev/null

# Swap, if the box has none (Bento's has 3 GB, debian/trixie64 has none). `tiny` needs a little:
# llama-perplexity on the smoke model peaks at ~1.0 GB, and the VM has 0.9 GB.
if [ "$(wc -l < /proc/swaps)" -le 1 ]; then
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile > /dev/null && swapon /swapfile
  echo "/swapfile none swap sw 0 0" >> /etc/fstab
fi

# Login shells (also `vagrant ssh -c "..."`): the profile, the venv on PATH, and start in the repo.
cat > /etc/profile.d/cdogsim.sh <<EOF
export CDOGSIM_PROFILE=$PROFILE
export PATH="/home/vagrant/venv/bin:\$PATH"
cd /cdog
EOF

sudo -u vagrant -H bash -euo pipefail <<'EOF'
git config --global safe.directory /cdog   # the shared folder's owner can differ from the VM user
[ -x ~/venv/bin/python ] || python3 -m venv ~/venv
~/venv/bin/pip install -q --upgrade pip
~/venv/bin/pip install -q -e "/cdog/sim[dev]"
~/venv/bin/cdogsim fetch llamacpp wikitext2 hellaswag qwen2.5-0.5b-q4km
EOF

sudo -u vagrant -H CDOGSIM_PROFILE="$PROFILE" /home/vagrant/venv/bin/cdogsim doctor
