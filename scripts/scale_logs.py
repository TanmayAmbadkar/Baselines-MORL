import re
import os

# Refined Patterns for Rewards and Metrics
# 1. value=[76.8281 77.9735]
# 2. array([88.0502, 88.4299]) or array([88.0502, 88.4299], dtype=float32)
# 3. Hypervolume: 225914.4363
# 4. Expected Utility: 355.2547
# 5. wandb lines with metrics

def scale_match(match):
    prefix = match.group(1)
    nums_str = match.group(2)
    suffix = match.group(3)
    
    # Split by spaces, commas, or plus signs
    nums = re.split(r'([,\s]+)', nums_str)
    scaled_nums = []
    for part in nums:
        # Match floats, integers, scientific notation
        if re.match(r'^-?\d*\.?\d+([eE][+-]?\d+)?$', part.strip()):
            try:
                val = float(part.strip())
                scaled_nums.append(f"{val / 2.0:g}")
            except ValueError:
                scaled_nums.append(part)
        else:
            scaled_nums.append(part)
    
    return f"{prefix}{''.join(scaled_nums)}{suffix}"

def scale_single_num(match):
    prefix = match.group(1)
    num_str = match.group(2)
    try:
        val = float(num_str)
        return f"{prefix}{val / 2.0:g}"
    except ValueError:
        return match.group(0)

# Targeted Regexes
value_re = re.compile(r'(value=\[)([\d\.\-\seE\+\s,]+)(\])')
array_re = re.compile(r'(array\(\[)([\d\.\-\seE\+\s,]+)(\](?:, dtype=\w+)?\))')
hv_re = re.compile(r'(Hypervolume: )([\d\.\-]+)')
eu_re = re.compile(r'(Expected Utility: )([\d\.\-]+)')
wandb_re = re.compile(r'(wandb:\s+[\w/]*(?:vec_\d+|eum|hypervolume|scalarized_[\w/]+)\s+)([\d\.\-]+)')

def process_file(filepath):
    print(f"Processing {filepath}...")
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    new_lines = []
    for line in lines:
        # Filter for things that should NOT be scaled
        line_lower = line.lower()
        
        # 1. Skip weight vectors
        if "weight" in line_lower and "value" not in line_lower:
             new_lines.append(line)
             continue
        
        # 2. Skip W_corner (contains weight arrays)
        if "w_corner" in line_lower:
             new_lines.append(line)
             continue
             
        # 3. Skip Sparsity
        if "sparsity" in line_lower:
            new_lines.append(line)
            continue
            
        # 4. Skip float32, seeds, or other identifiers if they appear in protected contexts
        # (Already handled by keeping word-based prefixes in regex matches)
        
        # Apply scaling
        line = value_re.sub(scale_match, line)
        line = array_re.sub(scale_match, line)
        line = hv_re.sub(scale_single_num, line)
        line = eu_re.sub(scale_single_num, line)
        line = wandb_re.sub(scale_single_num, line)
        
        new_lines.append(line)
    
    new_filepath = filepath.replace(".log", "_rescaled.log")
    with open(new_filepath, 'w') as f:
        f.writelines(new_lines)
    print(f"Saved to {new_filepath}")

if __name__ == "__main__":
    files = [
        "/Users/tsa5252/Desktop/reward-decomposition/logs_gpi_ls_sweep/gpi_ls_ant_2obj_s0.log",
        "/Users/tsa5252/Desktop/reward-decomposition/logs_gpi_ls_sweep/gpi_ls_ant_2obj_s1.log",
        "/Users/tsa5252/Desktop/reward-decomposition/logs_gpi_ls_sweep/gpi_ls_ant_2obj_s2.log"
    ]
    for f in files:
        if os.path.exists(f):
            process_file(f)
        else:
            print(f"File not found: {f}")
