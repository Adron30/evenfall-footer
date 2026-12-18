#!/bin/zsh
# Final renders: same camera, three lights + a data pass (depth and material ids) for the web
cd "${0:A:h}"
for state in day dusk night_open; do
  /opt/homebrew/bin/blender -b --python scene.py -- --state $state --percent 75 --samples 256 --output renders/final_$state.png > renders/log_final_$state.txt 2>&1
  grep -E "wrote|Error" renders/log_final_$state.txt | tail -2
done
/opt/homebrew/bin/blender -b --python scene.py -- --state data --percent 75 --samples 16 --output renders/final_data.png > renders/log_final_data.txt 2>&1
grep -E "wrote|Error" renders/log_final_data.txt | tail -2
