OLD="/opt/aps/workdir/input/file/pretrain-linear-moe/YuLan-Pretrain/.venv"
NEW="/opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/megatron-for-agent/.venv"

echo "[1] Fixing pyvenv.cfg..."
sed -i "s|$OLD|$NEW|g" "$NEW/pyvenv.cfg"

echo "[2] Fixing activate scripts..."
sed -i "s|$OLD|$NEW|g" "$NEW/bin/activate"
sed -i "s|$OLD|$NEW|g" "$NEW/bin/activate.csh"
sed -i "s|$OLD|$NEW|g" "$NEW/bin/activate.fish"

echo "[3] Fixing shebang of bin/* ..."
for file in "$NEW/bin/"*; do
    if head -n 1 "$file" | grep -q "$OLD"; then
        sed -i "1 s|$OLD|$NEW|" "$file"
    fi
done

echo "Done!"
