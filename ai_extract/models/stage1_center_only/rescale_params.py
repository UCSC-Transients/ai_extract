# ai_extract/models/stage1_center_only/rescale_params.py

import torch

def rescale_params_stage1(norm_params, variable_param_mask=None, variable_param_ranges=None, ny=160):
    """
    Rescale normalized center parameters to physical values.
    Input:
        norm_params: tensor of shape (batch, 2) with values in [0, 1]
    Output:
        tensor of shape (batch, 21) with physical parameter values
    """
#    print("Norm params: ", norm_params)

    batch_size = norm_params.shape[0]
    out = torch.zeros((batch_size, 21), device=norm_params.device, dtype=torch.float32)

    # Fixed values
    width = 5.0
    t_order = 3
    fixed_params = {
        'width': width,
        'b_sample0': -15.0,
        'b_sample1': -10.0,
        'b_sample2': 10.0,
        'b_sample3': 15.0,
        't_nsum': 50,
        't_nlost': 10,
        't_step': 20,
        't_niterate': 3,
        't_low_reject': 3.0,
        't_high_reject': 3.0,
        't_order': t_order
    }

    # Default variable_param_mask and variable_param_ranges
    if variable_param_mask is None:
        variable_param_mask = [
            'blue_ap_center', 'red_ap_center'
        ]
    else:
        # Ensure all background parameters are present
        for p in ['b_sample0', 'b_sample1', 'b_sample2', 'b_sample3']:
            if p not in variable_param_mask:
                variable_param_mask.append(p)
                
    if variable_param_ranges is None:
        variable_param_ranges = {
            'blue_ap_center': (60.0, 100.0),
            'red_ap_center': (60.0, 100.0),
            # The ranges below are relative to center; actual values computed later
#            'b_sample0': (-30.0, -10.0),   # offset below center
#            'b_sample1': (-25.0, -5.0),   # offset below center
#            'b_sample2': (5.0, 25.0),   # offset above center
#            'b_sample3': (10.0, 30.0),   # offset above center
#            'blue_t_order': (2, 6),
#            'red_t_order': (2, 6),
        }

    for i, param_name in enumerate(variable_param_mask):
        param_min, param_max = variable_param_ranges.get(param_name, (0.0, 1.0))
        scaled_param = norm_params[:, i] * (param_max - param_min) + param_min
        if param_name == 'blue_ap_center':
            out[:, 5] = scaled_param
        elif param_name == 'red_ap_center':
            out[:, 6] = scaled_param

    # Fill outputs
    out[:, 0] = fixed_params['width']
    out[:, 1] = fixed_params['b_sample0']
    out[:, 2] = fixed_params['b_sample1']
    out[:, 3] = fixed_params['b_sample2']
    out[:, 4] = fixed_params['b_sample3']
    out[:, 7] = fixed_params['t_nsum']
    out[:, 8] = fixed_params['t_nlost']
    out[:, 9] = fixed_params['t_order']
    out[:, 10] = fixed_params['t_step']
    out[:, 11] = fixed_params['t_niterate']
    out[:, 12] = fixed_params['t_low_reject']
    out[:, 13] = fixed_params['t_high_reject']

    return out
