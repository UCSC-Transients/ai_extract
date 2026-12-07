import os
import tempfile

# Template .par used only by write_modified_par (legacy callers); resolved from this file, not CWD.
_OBS1_PAR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "obs1.par")


def write_modified_par(params_dict, base_par_file=None, verbose=False):
    if base_par_file is None:
        base_par_file = _OBS1_PAR
    # Modify params_dict 'b_sample' if it is a list or tuple of four values
    if "b_sample" in params_dict and isinstance(params_dict["b_sample"], (list, tuple)) and len(params_dict["b_sample"]) == 4:
        params_dict["b_sample"] = (
            f'"{params_dict["b_sample"][0]}:{params_dict["b_sample"][1]},'
            f'{params_dict["b_sample"][2]}:{params_dict["b_sample"][3]}"'
        )
    if "blue_t_sample" in params_dict and isinstance(params_dict["blue_t_sample"], (list, tuple)) and len(params_dict["blue_t_sample"]) == 2:
        params_dict["t_sample"] = f'"{params_dict["blue_t_sample"][0]}:{params_dict["blue_t_sample"][1]}"'

    if "red_t_sample" in params_dict and isinstance(params_dict["red_t_sample"], (list, tuple)) and len(params_dict["red_t_sample"]) == 2:
        params_dict["t_sample"] = f'"{params_dict["red_t_sample"][0]}:{params_dict["red_t_sample"][1]}"'

    if verbose:
        print("PAR")
        print(params_dict)
    # Read template .par file
    with open(base_par_file, "r") as f:
        lines = f.readlines()

    # Modify lines with params_dict values
    new_lines = []
    for line in lines:
        if not line.strip():
            new_lines.append(line)
            continue
        parts = line.strip().split(",")
        key = parts[0].strip()
        if key in params_dict:
            val = params_dict[key]
            if isinstance(val, bool):
                val_str = "yes" if val else "no"
            else:
                val_str = str(val)
            # Replace the 4th field (index 3) with val_str
            # Keep other fields intact
            while len(parts) < 4:
                parts.append("")
            parts[3] = val_str
            new_line = ",".join(parts) + "\n"
            new_lines.append(new_line)
        else:
            new_lines.append(line)

    # Write modified content to temp .par file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".par", delete=False) as tmp_par_file:
        par_filename = tmp_par_file.name
        tmp_par_file.writelines(new_lines)

    return par_filename


def run_apall(input_fits, params_dict, output_txt, plot=False, plot_trace=False, plot_background=False, verbose=False, **measurement_inputs):
    """
    Run the Python extraction pipeline. Does not depend on process CWD; params are passed in-memory.
    """
    from ai_extract.utils.simple_apall import run_apall as _simple_run_apall

    params_dict = params_dict.copy()
    return _simple_run_apall(
        input_fits,
        params_dict,
        output_txt,
        plot=plot,
        plot_trace=plot_trace,
        plot_background=plot_background,
        verbose=verbose,
        **measurement_inputs,
    )
