cd ~/work/ViPanoSeek
export HF_HOME=~/work/.hf PATH=~/work/env-lf/bin:$PATH
P=~/work/env/bin/python
for spec in "panoseeker Qwen/Qwen3-VL-4B-Instruct" "hvs humanoid-vstar/HVS-3B-sft-only"; do
  set -- $spec
  ~/work/env/bin/hf download $2 > /dev/null 2>&1
  cmd=$($P -c "import sys;sys.path.insert(0,\"competitors\");import $1;print($1.run_cmd(\"dev\",\"$2\"))")
  start=$(date +%s); bash -c "$cmd" > out/competitors/$1_zs_dev.log 2>&1; echo "$1 exit $? sec $(( $(date +%s) - start ))" >> out/competitors/zs.log
done
