# Copyright 2026 Jiyue He
# Contact: jiyuehe@alumni.upenn.edu
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
from PIL import Image # pip install pillow
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import subprocess
import sys
import os
import plotly.graph_objects as go

# read patient data info
# ==================================================
def read_info_csv(directory):
    method = 1  # 1: directly read the online Google Sheet. 2: download the Google Sheet as csv and put in folder directory['data'], then read it

    if method == 1:
        source = 'https://docs.google.com/spreadsheets/d/1XT3N8dlEIWSxM9se9UjI48eXQAc5F-UxXf7yMfPPdOI/export?format=csv&gid=2056874708'
    elif method == 2:
        source = Path(directory['data']) / 'carto_data_notes.csv'

    df = pd.read_csv(source, dtype=str)

    patients = []
    for _, row in df.iterrows():
        patient = {
            'quality': row.get('Quality', ''),
            'id': row.get('Patient ID', ''),
            'zip_file_name': row.get('Zip File Name', ''),
            'mesh': row.get('Map Name', ''),
            'atrium_flag': row.get('Atrium Flag', ''),
            'rhythm': row.get('Arrhythmia Note', ''),
            'mapping_connector': str(row.get('Mapping Connector Name', '') or ''),
            'mapping_catheter': row.get('Mapping Catheter Name', ''),
            'mapping_electrode_style': row.get('Mapping Electrode Name Style', ''),
            'coronary_sinus_connector': str(row.get('Coronary Sinus Connector Name', '') or ''),
            'coronary_sinus_electrode_style': row.get('Coronary Sinus Electrode Name Style', ''),
            'mapping_electrode_prefix': '',
            'coronary_sinus_electrode_prefix': '',
        }

        if '_B_' in patient['mapping_connector']:
            patient['mapping_electrode_prefix'] = '20B'
        elif '_A_' in patient['mapping_connector']:
            patient['mapping_electrode_prefix'] = '20A'
        elif 'MCC_DX_' in patient['mapping_connector']:
            patient['mapping_electrode_prefix'] = 'MCC_Dx'

        if '_B_' in patient['coronary_sinus_connector']:
            patient['coronary_sinus_electrode_prefix'] = '20B'
        elif '_A_' in patient['coronary_sinus_connector']:
            patient['coronary_sinus_electrode_prefix'] = '20A'

        patients.append(patient)

    # fill in the blanks
    for i, patient in enumerate(patients):
        if pd.isna(patient['id']):
            patient['id'] = patients[i-1]['id'] # patient references the same object in patients, so modifying patient also modifies patients
            patient['zip_file_name'] = patients[i-1]['zip_file_name']

    return patients

# obj. 3D mesh file
# ==================================================
def load_obj(file_directory, mesh_name):
    file_path = file_directory / f'{mesh_name}.obj'

    vertex = []
    face = []
    with open(file_path, 'r', encoding='utf-8') as fid:
        for line in fid:
            if line.startswith('v '):
                vertex.append(np.fromstring(line[2:], sep=' '))
            elif line.startswith('f '):
                # subtract 1 to convert 1-based OBJ indices to 0-based python indices
                face.append(np.fromstring(line[2:], sep=' ', dtype=int) - 1)

    vertex =  np.asarray(vertex)
    face = np.asarray(face, dtype=int)

    return vertex, face

def save_obj(file_directory, mesh_name, vertex, face):
    file_path = file_directory / f'{mesh_name}.obj'

    with open(file_path, 'w', encoding='utf-8') as fid:
        for v in vertex:
            fid.write(f'v {v[0]} {v[1]} {v[2]}\n')
        for f in face:
            # add 1 to convert 0-based python indices to 1-based OBJ indices
            fid.write(f'f {f[0]+1} {f[1]+1} {f[2]+1}\n')

# load npz file
# ==================================================
def load_npz(file_path):
    data_temp = np.load(file_path, allow_pickle=True)
    data = {}
    for key in data_temp.files:
        value = data_temp[key]
        if isinstance(value, np.ndarray) and value.dtype == object and value.shape == ():
            value = value.item()
        data[key] = value
        
    return data

# color mapping
# ==================================================
def convert_value_to_red_blue(data, data_min, data_max, data_threshold):
    non_active_id = (data <= data_threshold) | np.isnan(data) | (data == -1) # identify non-active regions (below threshold or NaN) before processing
    data_clipped = np.clip(data, data_min, data_max) # clip values (NaN will remain NaN after clipping)
    hue = (data_clipped - data_min) / (data_max - data_min) * (240.0 / 360.0) # calculate hue (NaN values will produce NaN hue)

    # assign color using HSV colormap
    hsv = np.zeros((hue.size, 3))
    hsv[:, 0] = np.nan_to_num(hue, nan=0.0)  # Replace NaN with 0 for color calculation
    hsv[:, 1] = 1.0
    hsv[:, 2] = 1.0
    map_color = mcolors.hsv_to_rgb(hsv)

    map_color[non_active_id, :] = 0.5 # assign non-active regions (including NaN) to gray

    return map_color

def convert_value_to_red_magenta(data, data_min, data_max, data_threshold):
    non_active_id = (data <= data_threshold) | np.isnan(data) # identify non-active regions (below threshold or NaN) before processing
    data_clipped = np.clip(data, data_min, data_max) # clip values (NaN will remain NaN after clipping)
    normalized = (data_clipped - data_min) / (data_max - data_min)

    # full wrapped hue cycle: 0 and 1 both become red
    hue = np.mod(normalized, 1.0)

    # assign color using HSV colormap
    hsv = np.zeros((hue.size, 3))
    hsv[:, 0] = np.nan_to_num(hue, nan=0.0)  # Replace NaN with 0 for color calculation
    hsv[:, 1] = 1.0
    hsv[:, 2] = 1.0
    map_color = mcolors.hsv_to_rgb(hsv)

    map_color[non_active_id, :] = 0.5 # assign non-active regions (including NaN) to gray
    
    return map_color

def convert_value_to_purple_yellow(data, data_min, data_max, data_threshold):
    non_active_id = (data <= data_threshold) | np.isnan(data) # identify non-active regions (below threshold or NaN) before processing
    data_clipped = np.clip(data, data_min, data_max) # clip values (NaN will remain NaN after clipping)
    normalized = (data_clipped - data_min) / (data_max - data_min) # normalize data to range [0, 1]
    viridis = plt.cm.viridis # use Viridis colormap (purple/dark blue -> cyan -> green -> yellow)
    map_color = viridis(np.nan_to_num(normalized, nan=0.0))[:, :3]  # take only RGB, drop alpha
    map_color[non_active_id, :] = 0.5 # assign non-active regions to gray
    
    return map_color

# figure setting related
# ==================================================
def set_axes_equal(ax): 
    # make 3D plot axes have equal scale so spheres look like spheres
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()
    max_range = max([abs(x_limits[1] - x_limits[0]), abs(y_limits[1] - y_limits[0]), abs(z_limits[1] - z_limits[0])]) / 2.0
    ax.set_xlim3d([np.mean(x_limits) - max_range, np.mean(x_limits) + max_range])
    ax.set_ylim3d([np.mean(y_limits) - max_range, np.mean(y_limits) + max_range])
    ax.set_zlim3d([np.mean(z_limits) - max_range, np.mean(z_limits) + max_range])

def crop_image(image_file_name): # crop image to remove excess whitespace
    img = Image.open(image_file_name).convert("RGBA")
    data = np.array(img)

    threshold = 245  # define near-white as background
    mask = np.any(data[:, :, :3] < threshold, axis=2)
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        return

    img.crop((cols[0], rows[0], cols[-1] + 1, rows[-1] + 1)).save(image_file_name)

# electroanatomical maps
# ==================================================
def electroanatomical_map_on_voxel_cube(voxel, value_voxel, color_tpye, fig_name):
    data = value_voxel
    data_min = np.nanmin(data)
    data_max = np.nanmax(data)
    data_threshold = data_min-0.1 # a little small than data_min, so that places with value of data_min will have color

    if color_tpye == 'red-blue':
        color = convert_value_to_red_blue(data, data_min, data_max, data_threshold)
    elif color_tpye == 'red-magenta':
        color = convert_value_to_red_magenta(data, data_min, data_max, data_threshold)

    # Find the grid spacing so adjacent cubes meet without gaps.
    axis_steps = [
        np.diff(np.unique(voxel[:, axis]))
        for axis in range(3)
    ]
    positive_steps = [steps[steps > 0] for steps in axis_steps if steps.size]
    spacing = min(np.min(steps) for steps in positive_steps) if positive_steps else 1.0

    origin = np.min(voxel, axis=0)
    voxel_index = np.rint((voxel - origin) / spacing).astype(int)
    grid_shape = tuple(np.max(voxel_index, axis=0) + 1)

    # One collection is much cheaper to draw than the separate collection
    # ax.voxels creates for each cube. Include only faces with no neighbour.
    filled = np.zeros(np.asarray(grid_shape) + 2, dtype=bool)
    padded_index = voxel_index + 1
    filled[tuple(padded_index.T)] = True
    face_offsets = np.array([
        [[-.5, -.5, -.5], [-.5, -.5, .5], [-.5, .5, .5], [-.5, .5, -.5]],
        [[.5, -.5, -.5], [.5, .5, -.5], [.5, .5, .5], [.5, -.5, .5]],
        [[-.5, -.5, -.5], [.5, -.5, -.5], [.5, -.5, .5], [-.5, -.5, .5]],
        [[-.5, .5, -.5], [-.5, .5, .5], [.5, .5, .5], [.5, .5, -.5]],
        [[-.5, -.5, -.5], [-.5, .5, -.5], [.5, .5, -.5], [.5, -.5, -.5]],
        [[-.5, -.5, .5], [.5, -.5, .5], [.5, .5, .5], [-.5, .5, .5]],
    ])
    neighbours = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0],
                           [0, 1, 0], [0, 0, -1], [0, 0, 1]])
    faces = []
    face_colors = []
    for offset, corners in zip(neighbours, face_offsets):
        adjacent = padded_index + offset
        visible = ~filled[tuple(adjacent.T)]
        if np.any(visible):
            centers = origin + voxel_index[visible] * spacing
            faces.append(centers[:, None, :] + corners[None, :, :] * spacing)
            face_colors.append(color[visible])

    surface_faces = np.concatenate(faces)
    surface_colors = np.concatenate(face_colors)

    vertices = surface_faces.reshape(-1, 3)
    quad_indices = np.arange(len(surface_faces) * 4).reshape(-1, 4)
    triangle_colors = np.repeat(surface_colors, 2, axis=0)
    triangle_colors = [
        f'rgb({r}, {g}, {b})'
        for r, g, b in np.rint(triangle_colors * 255).astype(int)
    ]
    fig = go.Figure(data=go.Mesh3d(
        x=vertices[:, 0],
        y=vertices[:, 1],
        z=vertices[:, 2],
        i=np.column_stack((quad_indices[:, 0], quad_indices[:, 0])).ravel(),
        j=np.column_stack((quad_indices[:, 1], quad_indices[:, 2])).ravel(),
        k=np.column_stack((quad_indices[:, 2], quad_indices[:, 3])).ravel(),
        facecolor=triangle_colors,
        flatshading=True,
        showscale=False,
    ))
    lower = origin - spacing / 2
    upper = origin + (np.asarray(grid_shape) - .5) * spacing

    elev, azim = 70, -70

    elev = np.deg2rad(elev)
    azim = np.deg2rad(azim)
    camera_eye = dict(
        x=2.2 * np.cos(elev) * np.cos(azim),
        y=2.2 * np.cos(elev) * np.sin(azim),
        z=2.2 * np.sin(elev),
    )
    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False, range=[lower[0], upper[0]]),
            yaxis=dict(visible=False, range=[lower[1], upper[1]]),
            zaxis=dict(visible=False, range=[lower[2], upper[2]]),
            aspectmode='data',
            dragmode='orbit',
            camera=dict(
                eye=camera_eye,
                up=dict(x=0, y=0, z=1),
            ),
        ),
        margin=dict(l=0, r=0, t=0, b=0),
    )

    output_path = Path(fig_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # fig.write_html(output_path.with_suffix(".html"), include_plotlyjs=True)
    fig.write_image(output_path, scale=2)
    crop_image(output_path)

# plots for Carto3 data
# ==================================================
def plot_mesh(vertex, face, save_flag, edge_flag, file_path_mesh):
    vertex = np.asarray(vertex)
    face = np.asarray(face, dtype=int)

    # Convert Matplotlib-style elev/azim to Plotly camera eye coordinates.
    # elev=70, azim=-70 corresponds to a camera elevated above the X-Y plane and rotated in the negative azimuth direction.
    elev_deg = 70.0
    azim_deg = -70.0
    radius = 1.5
    azim_rad = np.deg2rad(azim_deg)
    elev_rad = np.deg2rad(elev_deg)
    camera_eye = dict(
        x=radius * np.cos(elev_rad) * np.cos(azim_rad),
        y=radius * np.cos(elev_rad) * np.sin(azim_rad),
        z=radius * np.sin(elev_rad),
    )

    mesh = go.Mesh3d(
        x=vertex[:, 0],
        y=vertex[:, 1],
        z=vertex[:, 2],
        i=face[:, 0],
        j=face[:, 1],
        k=face[:, 2],
        opacity=1.0,
        color='lightgray',
        flatshading=False,
        hoverinfo='skip',
        showscale=False,
    )

    fig = go.Figure(data=[mesh])
    if edge_flag == 1:
        edge_color = 'darkgray'
        edge_width = 1.0

        edge_x = []
        edge_y = []
        edge_z = []
        for tri in face:
            for a, b in [(0, 1), (1, 2), (2, 0)]:
                edge_x.extend([vertex[tri[a], 0], vertex[tri[b], 0], None])
                edge_y.extend([vertex[tri[a], 1], vertex[tri[b], 1], None])
                edge_z.extend([vertex[tri[a], 2], vertex[tri[b], 2], None])

        edge_trace = go.Scatter3d(
            x=edge_x,
            y=edge_y,
            z=edge_z,
            mode='lines',
            line=dict(color=edge_color, width=edge_width),
            hoverinfo='skip',
            showlegend=False,
        )
        fig.add_trace(edge_trace)

    fig.update_layout(
        margin=dict(l=0, r=0, b=0, t=0),
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode='data',
            camera=dict(
                eye=camera_eye,
                center=dict(x=0, y=0, z=0),
                up=dict(x=0, y=0, z=1),
            ),
            dragmode='orbit',
            xaxis_visible=False,
            yaxis_visible=False,
            zaxis_visible=False,
            camera_eye=camera_eye,
            camera_center=dict(x=0, y=0, z=0),
            camera_up=dict(x=0, y=0, z=1),
        ),
        paper_bgcolor='white',
        plot_bgcolor='white',
    )

    if save_flag == 1:
        png_path = f'{file_path_mesh}.png'
        fig.write_image(png_path, scale=2)
        crop_image(png_path)

        html_path = f'{file_path_mesh}.html'
        fig.write_html(html_path, include_plotlyjs='cdn')

    return fig

def plot_all_electrode_positions_in_mesh(vertex, face, electrode_positions, save_flag, file_path):
    # triangular mesh
    fig = plot_mesh(vertex, face, 0, 0, [])
    fig.data[0].opacity = 0.3

    # electrodes
    fig.add_trace(go.Scatter3d(
        x=electrode_positions[:, 0],
        y=electrode_positions[:, 1],
        z=electrode_positions[:, 2],
        mode='markers',
        marker=dict(size=2, color='blue', opacity=1),
        name='Electrodes',
        showlegend=False
    ))

    if save_flag == 1:
        png_path = f'{file_path}.png'
        fig.write_image(png_path, scale=2)
        crop_image(png_path)

        html_path = f'{file_path}.html'
        fig.write_html(html_path, include_plotlyjs='cdn')

def plot_electrode_electrogram(result_folder, electrode, electrode_point_info, p_id, file_name_prefix):
    # plot some example electrograms
    total_segments = electrode.shape[0]
    if total_segments <= 5:
        e_ids = np.arange(total_segments)
    else:
        e_ids = np.linspace(0, total_segments - 1, 5, dtype=int) # 5 uniformly spaced indices

    egm_unipolar = np.zeros((len(e_ids), 2500))
    unipolar_name = [None] * len(e_ids)
    egm_bipolar = np.zeros((len(e_ids), 2500))
    bipolar_name = [None] * len(e_ids)
    egm_reference = np.zeros((len(e_ids), 2500))
    reference_name = [None] * len(e_ids)
    egm_surface = np.zeros((len(e_ids), 2500))

    woi = np.zeros((len(e_ids), 2))
    k = 0
    for i in e_ids:
        temp = electrode[i]['unipolar']
        if temp is not None:
            egm_unipolar[k, :] = temp
            unipolar_name[k] = electrode[i]['unipolar_name']
            
        temp = electrode[i]['bipolar']
        if temp is not None:
            egm_bipolar[k, :] = temp
            bipolar_name[k] = electrode[i]['bipolar_name']

        temp = electrode[i]['reference']
        if temp is not None:
            egm_reference[k, :] = temp
            reference_name[k] = electrode[i]['reference_name']

        temp = electrode[i]['surface'][:,0] # 0th is the V1 channel
        if temp is not None:
            egm_surface[k, :] = temp

        woi[k, :] = electrode_point_info[i]['window_of_interest']
        k += 1

    # plot the electrograms of the example electrodes
    t = np.arange(egm_unipolar.shape[1])
    for i in range(len(e_ids)):
        fig, axs = plt.subplots(4, 1, figsize=(10, 12))

        woi_start = int(woi[i, 0])
        woi_end = int(woi[i, 1])
        
        egm = egm_unipolar[i,:]
        axs[0].plot(t[:woi_start], egm[:woi_start], color='blue') # plot before woi
        axs[0].plot(t[woi_start:woi_end], egm[woi_start:woi_end], color='red') # plot woi region
        axs[0].plot(t[woi_end:], egm[woi_end:], color='blue') # plot after woi
        title = f'Unipolar Electrograms ({unipolar_name[i]})'
        axs[0].set_title(title)
        axs[0].grid(True, alpha=1)

        egm = egm_bipolar[i,:]
        axs[1].plot(t[:woi_start], egm[:woi_start], color='blue') # plot before woi
        axs[1].plot(t[woi_start:woi_end], egm[woi_start:woi_end], color='red') # plot woi region
        axs[1].plot(t[woi_end:], egm[woi_end:], color='blue') # plot after woi
        title = f'Bipolar Electrograms ({bipolar_name[i]})'
        axs[1].set_title(title)
        axs[1].grid(True, alpha=1)

        egm = egm_reference[i,:]
        axs[2].plot(t[:woi_start], egm[:woi_start], color='blue') # plot before woi
        axs[2].plot(t[woi_start:woi_end], egm[woi_start:woi_end], color='red') # plot woi region
        axs[2].plot(t[woi_end:], egm[woi_end:], color='blue') # plot after woi
        title = f'Reference Electrograms ({reference_name[i]})'
        axs[2].set_title(title)
        axs[2].grid(True, alpha=1)

        egm = egm_surface[i,:]
        axs[3].plot(t[:woi_start], egm[:woi_start], color='blue') # plot before woi
        axs[3].plot(t[woi_start:woi_end], egm[woi_start:woi_end], color='red') # plot woi region
        axs[3].plot(t[woi_end:], egm[woi_end:], color='blue') # plot after woi
        title = 'Surface Electrograms (V1)'
        axs[3].set_title(title)
        axs[3].grid(True, alpha=1)

        plt.tight_layout()
        file_path = str(result_folder / f'{p_id}_{file_name_prefix}_electrode_{e_ids[i]}.png')
        plt.savefig(file_path)
        plt.close()

def catheter_position_in_mesh(vertex, face, catheter, file_path):
    total_segments = len(catheter['mapping_position_unipolar'])
    if total_segments <= 5:
        segment_ids = range(total_segments)
    else:
        segment_ids = np.linspace(0, total_segments - 1, 5, dtype=int) # 5 uniformly spaced indices

    for s_id in segment_ids:
        mapping_position_unipolar = catheter['mapping_position_unipolar'][s_id]
        mapping_position_bipolar = catheter['mapping_position_bipolar'][s_id]
        coronary_sinus_position_unipolar = catheter['coronary_sinus_position_unipolar'][s_id]
        coronary_sinus_position_bipolar = catheter['coronary_sinus_position_bipolar'][s_id]

        # triangular mesh
        fig = plot_mesh(vertex, face, 0, 0, [])
        fig.data[0].opacity = 0.3

        # electrodes
        fig.add_trace(go.Scatter3d(
            x=mapping_position_unipolar[:, 0],
            y=mapping_position_unipolar[:, 1],
            z=mapping_position_unipolar[:, 2],
            mode='markers',
            marker=dict(size=2, color='blue', opacity=1),
            name='Electrodes',
            showlegend=False
        ))

        fig.add_trace(go.Scatter3d(
            x=mapping_position_bipolar[:, 0],
            y=mapping_position_bipolar[:, 1],
            z=mapping_position_bipolar[:, 2],
            mode='markers',
            marker=dict(size=2, color='cyan', opacity=1),
            name='Electrodes',
            showlegend=False
        ))

        if coronary_sinus_position_unipolar is not None:
            fig.add_trace(go.Scatter3d(
                x=coronary_sinus_position_unipolar[:, 0],
                y=coronary_sinus_position_unipolar[:, 1],
                z=coronary_sinus_position_unipolar[:, 2],
                mode='markers',
                marker=dict(size=2, color='yellow', opacity=1),
                name='Electrodes',
                showlegend=False
            ))

        if coronary_sinus_position_bipolar is not None:
            fig.add_trace(go.Scatter3d(
                x=coronary_sinus_position_bipolar[:, 0],
                y=coronary_sinus_position_bipolar[:, 1],
                z=coronary_sinus_position_bipolar[:, 2],
                mode='markers',
                marker=dict(size=2, color='magenta', opacity=1),
                name='Electrodes',
                showlegend=False
            ))

        # save the figure
        png_path = f'{file_path}_{s_id}.png'
        fig.write_image(png_path, scale=2)
        crop_image(png_path)

        html_path = f'{file_path}_{s_id}.html'
        fig.write_html(html_path, include_plotlyjs='cdn')

def simplify_electrode_name(electrode_name):
    # remove the common prefix in the electrode names to make it shorter for display
    prefixes = ['MCC_Dx_UniPolar_', 'MCC_Dx_BiPolar_', 'Deca', '20A_', '20B_', 'CS_']
    
    # Handle both single string and list of strings
    is_single_string = isinstance(electrode_name, str)
    if is_single_string:
        electrode_name = [electrode_name]
    
    simplified_names = []
    for name in electrode_name:
        simplified_name = name
        for prefix in prefixes:
            # replace all occurrences of the prefix in this name
            simplified_name = simplified_name.replace(prefix, '')
        simplified_names.append(simplified_name)
    
    # return a string if input was a string, otherwise return list
    return simplified_names[0] if is_single_string else simplified_names

def catheter_electrogram_draw(egm, electrode_name, egm_ref, reference_channel_name, woi, title, ax):
    electrode_name_display = simplify_electrode_name(electrode_name)
    reference_channel_name_display = simplify_electrode_name(reference_channel_name)
    
    # find out the scale factor
    egm_display = np.zeros_like(egm)
    egm_magnitude = np.zeros(egm.shape[1])
    for e_id in range(egm.shape[1]):
        temp = egm[:, e_id]
        egm_magnitude[e_id] = np.max(temp) - np.min(temp)
    scale_factor = 1 / np.max(egm_magnitude) # scale the largest amplitude to 1

    for e_id in range(egm.shape[1]):
        temp = egm[:, e_id]
        temp = temp * scale_factor # normalize
        egm_display[:, e_id] = temp + e_id + 1

    egm_ref_magnitude = np.max(egm_ref) - np.min(egm_ref)
    egm_ref_display = egm_ref / egm_ref_magnitude # normalize

    t = np.arange(egm.shape[0])
    woi_start = int(woi[0])
    woi_end = int(woi[1])

    # reference electrogram
    ax.plot(t[:woi_start], egm_ref_display[:woi_start], color='c') # plot before woi
    ax.plot(t[woi_start:woi_end], egm_ref_display[woi_start:woi_end], color='red') # plot woi region
    ax.plot(t[woi_end:], egm_ref_display[woi_end:], color='c') # plot after woi

    # electrogram of each electrode of the catheter
    for i in range(egm_display.shape[1]):
        ax.plot(t[:woi_start], egm_display[:woi_start, i], color='b') # plot before woi
        ax.plot(t[woi_start:woi_end], egm_display[woi_start:woi_end, i], color='red') # plot woi region
        ax.plot(t[woi_end:], egm_display[woi_end:, i], color='b') # plot after woi

    ax.set_title(title)
    ax.set_xlabel('Time (ms)')
    ax.set_yticks([0] + list(range(1, egm_display.shape[1] + 1)))
    electrode_name_and_magnitude = [f'{name}, {mag:.2f}' for name, mag in zip(electrode_name_display, egm_magnitude)]
    ax.set_yticklabels([f'{reference_channel_name_display}, {egm_ref_magnitude:.2f}'] + electrode_name_and_magnitude)
    ax.grid(True, alpha=1)
    plt.tight_layout()

def catheter_electrogram(catheter, result_folder, p_id, file_name_prefix):
    # example recording segments to plot
    N = len(catheter['mapping_electrogram_unipolar'])
    if N <= 5:
        segment_ids = range(N)
    else:
        segment_ids = np.linspace(0, N - 1, 5, dtype=int) # 5 uniformly spaced indices

    reference_channel_names = catheter['reference_name']
    surface_channel_names = catheter['surface_name']
    for s_id in segment_ids:
        mapping_electrogram_unipolar = catheter['mapping_electrogram_unipolar'][s_id]
        mapping_electrode_name_unipolar = catheter['mapping_name_unipolar'][s_id]
        mapping_electrogram_bipolar = catheter['mapping_electrogram_bipolar'][s_id]
        mapping_electrode_name_bipolar = catheter['mapping_name_bipolar'][s_id]

        coronary_sinus_electrogram_unipolar = catheter['coronary_sinus_electrogram_unipolar'][s_id]
        coronary_sinus_electrode_name_unipolar = catheter['coronary_sinus_name_unipolar'][s_id]
        coronary_sinus_electrogram_bipolar = catheter['coronary_sinus_electrogram_bipolar'][s_id]
        coronary_sinus_electrode_name_bipolar = catheter['coronary_sinus_name_bipolar'][s_id]

        surface_electrogram = catheter['surface_electrogram'][s_id]
        woi = catheter['window_of_interest'][s_id]
        egm_ref = catheter['reference_electrogram'][s_id]

        fig, ax = plt.subplots(1, 5, figsize=(20, 8))

        # mapping catheter unipolar electrograms
        if mapping_electrogram_unipolar.shape[1] != 0:
            catheter_electrogram_draw(mapping_electrogram_unipolar, mapping_electrode_name_unipolar, egm_ref, reference_channel_names[s_id], woi, 'Unipolar Electrograms', ax[0])

        # mapping catheter bipolar electrograms
        if mapping_electrogram_bipolar.shape[1] != 0:
            egm = mapping_electrogram_bipolar
            electrode_name = mapping_electrode_name_bipolar
            reference_channel_name = reference_channel_names[s_id]
            title = 'Bipolar Electrograms'
            catheter_electrogram_draw(egm, electrode_name, egm_ref, reference_channel_name, woi, title, ax[1])

        # surface electrograms
        catheter_electrogram_draw(surface_electrogram, surface_channel_names, egm_ref, reference_channel_names[s_id], woi, 'Surface Electrograms', ax[2])

        # coronary sinus catheter bipolar electrograms
        if coronary_sinus_electrogram_bipolar.shape[1] != 0:
            number_of_cs_bipolar = coronary_sinus_electrogram_bipolar.shape[1]
            catheter_electrogram_draw(coronary_sinus_electrogram_bipolar, coronary_sinus_electrode_name_bipolar[0:number_of_cs_bipolar], egm_ref, reference_channel_names[s_id], woi, 'Coronary Sinus Bipolar Electrograms', ax[3])

        # coronary sinus catheter unipolar electrograms
        if coronary_sinus_electrogram_unipolar.shape[1] != 0:
            number_of_cs_unipolar = coronary_sinus_electrogram_unipolar.shape[1]
            catheter_electrogram_draw(coronary_sinus_electrogram_unipolar, coronary_sinus_electrode_name_unipolar[0:number_of_cs_unipolar], egm_ref, reference_channel_names[s_id], woi, 'Coronary Sinus Unipolar Electrograms', ax[4])

        # save the figure
        file_path = str(result_folder / f'{p_id}_{file_name_prefix}_electrode_{s_id}.png')
        plt.savefig(file_path)
        plt.close()

# show arrhythmia simulation initial conditions
# ==================================================
def show_mesh_and_node_flag(node, face, node_flag, color_map, show_edge_flag=1, save_png_flag=0, save_html_flag=0, save_path=None):
    if show_edge_flag == 1:
        vertex_color = np.full((len(node_flag), 3), 1.0, dtype=float) # initialize vertex colors to white
    elif show_edge_flag == 0:
        vertex_color = np.full((len(node_flag), 3), 0.8, dtype=float) # initialize vertex colors to light gray

    for flag_value, color in color_map.items():
        vertex_ids = np.where(node_flag == int(flag_value))[0]
        vertex_color[vertex_ids] = np.asarray(color, dtype=float)

    fi, fj, fk = face[:, 0], face[:, 1], face[:, 2]

    # estimate which vertices face each candidate camera direction.
    tri = node[face]
    face_normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])

    vertex_normal = np.zeros_like(node, dtype=float)
    for corner in range(3):
        np.add.at(vertex_normal, face[:, corner], face_normal)

    length = np.linalg.norm(vertex_normal, axis=1)
    vertex_normal /= np.maximum(length[:, None], 1e-12)

    flagged = node_flag == 1
    mesh_center = node.mean(axis=0)
    if np.any(flagged):
        flagged_center = node[flagged].mean(axis=0)
        target_direction = flagged_center - mesh_center
        target_length = np.linalg.norm(target_direction)
        if target_length > 1e-12:
            target_direction /= target_length
        else:
            target_direction = vertex_normal[flagged].mean(axis=0)
            target_length = np.linalg.norm(target_direction)
            if target_length > 1e-12:
                target_direction /= target_length
    else:
        flagged_center = mesh_center
        target_direction = np.array([0.0, 0.0, 1.0])

    best_score = -1
    azim_deg, elev_deg = -70, 70  # fallback

    if np.any(flagged):
        for az in range(-180, 180, 5):
            for el in range(-90, 90, 5):
                az_rad, el_rad = np.deg2rad([az, el])
                direction = np.array([
                    np.cos(el_rad) * np.cos(az_rad),
                    np.cos(el_rad) * np.sin(az_rad),
                    np.sin(el_rad),
                ])
                facing = vertex_normal @ direction > 0
                score = 2 * np.dot(direction, target_direction) + np.mean(facing[flagged])

                if score > best_score:
                    best_score = score
                    azim_deg, elev_deg = az, el

    azim_rad, elev_rad = np.deg2rad([azim_deg, elev_deg])
    view_center = mesh_center

    plot_node = node - view_center
    axis_extent = np.max(np.abs(plot_node), axis=0)
    axis_extent = np.maximum(axis_extent, np.max(axis_extent) * 1e-6)
    axis_extent = np.maximum(axis_extent, 1e-12)

    fig = go.Figure(data=[
        go.Mesh3d(
            x=plot_node[:, 0],
            y=plot_node[:, 1],
            z=plot_node[:, 2],
            i=fi,
            j=fj,
            k=fk,
            vertexcolor=vertex_color,
            flatshading=False,
            opacity=1,
        ),
    ])

    if show_edge_flag == 1:
        fig.add_trace(go.Scatter3d( # triangle edges
            x=np.stack([plot_node[fi, 0], plot_node[fj, 0], plot_node[fk, 0], plot_node[fi, 0], np.full(len(fi), None)], axis=1).ravel(),
            y=np.stack([plot_node[fi, 1], plot_node[fj, 1], plot_node[fk, 1], plot_node[fi, 1], np.full(len(fi), None)], axis=1).ravel(),
            z=np.stack([plot_node[fi, 2], plot_node[fj, 2], plot_node[fk, 2], plot_node[fi, 2], np.full(len(fi), None)], axis=1).ravel(),
            mode='lines',
            line=dict(color='gray', width=1),
            showlegend=False,
            hoverinfo='skip',
        ))

    radius = 1.5
    eye_x = radius * np.cos(elev_rad) * np.cos(azim_rad)
    eye_y = radius * np.cos(elev_rad) * np.sin(azim_rad)
    eye_z = radius * np.sin(elev_rad)

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False, showgrid=False, showbackground=False, range=[-axis_extent[0], axis_extent[0]]),
            yaxis=dict(visible=False, showgrid=False, showbackground=False, range=[-axis_extent[1], axis_extent[1]]),
            zaxis=dict(visible=False, showgrid=False, showbackground=False, range=[-axis_extent[2], axis_extent[2]]),
            dragmode='orbit',
            aspectmode='data',
            camera=dict(
                eye=dict(x=eye_x, y=eye_y, z=eye_z),
                up=dict(x=0, y=0, z=1),
            ),
        )
    )

    if save_png_flag == 1:
        # save as image
        fig.write_image(save_path, scale=2)

    if save_html_flag == 1:
        # save as html that can be opened in a web browser for interactive viewing
        html_path = os.path.splitext(save_path)[0] + '.html'
        fig.write_html(html_path, include_plotlyjs=True, full_html=True)
    
    if save_png_flag == 0 :
        fig.show()
