#!/bin/sh
set -eu
target=wheels/${2##*/}
if echo "$1  $target" | sha256sum -c --status 2>/dev/null; then exit 0; fi
for url in "https://repo.huaweicloud.com/repository/pypi/${2#https://files.pythonhosted.org/}" "$2"; do
  if curl --http1.1 -fsSL --connect-timeout 8 --max-time 150 -o "$target.downloading" "$url" && echo "$1  $target.downloading" | sha256sum -c -; then mv "$target.downloading" "$target"; exit 0; fi
done
echo "Failed $target"; exit 1
