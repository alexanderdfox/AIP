while true; do
  echo 'What?' | tee prompts.txt | ./aip -m 8 -f prompts.txt -x openai --model Qwen/Qwen3-0.6B > prompts.txt
  echo 'Why?' | tee prompts.txt | ./aip -m 8 -f prompts.txt -x openai --model Qwen/Qwen3-0.6B > prompts.txt
  echo 'When?' | tee prompts.txt | ./aip -m 8 -f prompts.txt -x openai --model Qwen/Qwen3-0.6B > prompts.txt
  echo 'Where?' | tee prompts.txt | ./aip -m 8 -f prompts.txt -x openai --model Qwen/Qwen3-0.6B > prompts.txt
  echo 'How?' | tee prompts.txt | ./aip -m 8 -f prompts.txt -x openai --model Qwen/Qwen3-0.6B > prompts.txt
done
