#!/bin/sh
# The `uv sync` options of an image build (backend/Dockerfile): the PyTorch build (TORCH_EXTRA), the engine extra
# (ENGINE_EXTRA; spark means the spark plugin) and a plugin-<name> extra for each name in PLUGINS. Plugins are
# installed as copies (--no-editable): their sources, the plugins build context, are mounted only during the build.
set -e
plugins="$PLUGINS"
# cloud-storage (GCS and Azure Blob) and hubs (Kaggle and OpenML) are always installed.
options="--extra ${TORCH_EXTRA:-cpu} --extra cloud-storage --extra hubs"
if [ "$ENGINE_EXTRA" = spark ]; then
    plugins="$plugins spark"
elif [ -n "$ENGINE_EXTRA" ]; then
    options="$options --extra $ENGINE_EXTRA"
fi
names=$(printf '%s\n' $plugins | sort -u)
for name in $names; do
    if [ ! -f "/plugins/modelwright-$name/pyproject.toml" ]; then
        echo "PLUGINS=$name needs the plugins: --build-context plugins=<repo>/plugins" >&2
        exit 1
    fi
    options="$options --extra plugin-$name"
done
[ -n "$names" ] && options="$options --no-editable"
echo "$options"
