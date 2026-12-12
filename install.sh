#!/usr/bin/env bash
set -euo pipefail

source_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
bin_dir="${GPUTOP_BIN_DIR:-$HOME/.local/bin}"
python3 "$source_dir/gputop.py" --version
mkdir -p -- "$bin_dir"
candidate="$(mktemp "$bin_dir/.gputop.XXXXXX")"
trap 'rm -f -- "$candidate"' EXIT
printf '#!/usr/bin/env bash\nexec python3 %q "$@"\n' "$source_dir/gputop.py" > "$candidate"
chmod 755 "$candidate"
mv -f -- "$candidate" "$bin_dir/gputop"
printf '已安装 %s\n' "$bin_dir/gputop"
