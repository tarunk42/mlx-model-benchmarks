#!/usr/bin/env bash
# Source this (do not execute) to point Hugging Face's cache at this
# workspace instead of the system-wide ~/.cache/huggingface.
#   source env.sh
export HF_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.hf_cache"
