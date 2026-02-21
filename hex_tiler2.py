from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import RegularPolygon
from sklearn.cluster import KMeans
import colorsys
import argparse

# Create the parser
parser = argparse.ArgumentParser(description="A simple argparse example")

# Add arguments
parser.add_argument("--image_path", help="Path to the input image", default="image.png")
parser.add_argument("--output_path", help="Save path to the output image", default="output.png")
parser.add_argument("--hex_size", help="Size of the hexagons in the output image", type=int, default=20)
parser.add_argument("--n_colors", help="Number of colors in the palette", type=int, default=12)
parser.add_argument("--contrast_weight", help="Weight for contrast enhancement", type=float, default=0.6)
parser.add_argument("--smoothing_passes", help="Number of smoothing passes", type=int, default=2)
parser.add_argument("--enhance_contrast", help="Enhance contrast of the output image", action="store_true", default=True)

# Parse the arguments
args = parser.parse_args()


def rgb_to_lab(rgb):
    """Convert RGB to LAB color space for better perceptual distance calculations."""
    rgb = np.array(rgb) / 255.0
    
    # Convert to XYZ first
    def gamma_correct(c):
        return ((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92
    
    rgb = np.array([gamma_correct(c) for c in rgb])
    
    # RGB to XYZ transformation matrix (sRGB)
    xyz = np.dot(rgb, np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041]
    ]))
    
    # Normalize for D65 illuminant
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    
    # XYZ to LAB
    def lab_func(t):
        return t**(1/3) if t > 0.008856 else (7.787 * t + 16/116)
    
    fx, fy, fz = [lab_func(c) for c in xyz]
    
    L = 116 * fy - 16
    a = 500 * (fx - fy)
    b = 200 * (fy - fz)
    
    return np.array([L, a, b])


def calculate_contrast_ratio(color1, color2):
    """Calculate contrast ratio between two colors using relative luminance."""
    def relative_luminance(rgb):
        rgb = np.array(rgb) / 255.0
        rgb = np.where(rgb <= 0.03928, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    
    l1 = relative_luminance(color1)
    l2 = relative_luminance(color2)
    
    lighter = max(l1, l2)
    darker = min(l1, l2)
    
    return (lighter + 0.05) / (darker + 0.05)


def generate_contrast_palette(image_path, n_colors=12, enhance_contrast=True):
    """Generate a palette that maximizes contrast and color diversity."""
    img = Image.open(image_path).convert("RGB")
    img_np = np.array(img)
    pixels = img_np.reshape(-1, 3)
    
    # Use K-means to find dominant colors
    kmeans = KMeans(n_clusters=n_colors*2, random_state=42, n_init=10)
    kmeans.fit(pixels)
    base_colors = kmeans.cluster_centers_.astype(int)
    
    # Convert to list of tuples to avoid numpy array comparison issues
    remaining_colors = [tuple(color) for color in base_colors]
    selected_colors = []
    
    # Add the darkest and lightest colors first for maximum contrast range
    luminances = [0.2126*c[0] + 0.7152*c[1] + 0.0722*c[2] for c in remaining_colors]
    darkest_idx = np.argmin(luminances)
    lightest_idx = np.argmax(luminances)
    
    selected_colors.append(remaining_colors[darkest_idx])
    remaining_colors.pop(darkest_idx)
    if lightest_idx > darkest_idx:
        lightest_idx -= 1
    selected_colors.append(remaining_colors[lightest_idx])
    remaining_colors.pop(lightest_idx)
    
    # Add remaining colors by maximizing minimum distance to already selected colors
    while len(selected_colors) < n_colors and remaining_colors:
        best_color = None
        best_min_distance = -1
        best_idx = -1
        
        for idx, candidate in enumerate(remaining_colors):
            # Calculate minimum distance to all selected colors in LAB space
            candidate_lab = rgb_to_lab(candidate)
            min_distance = float('inf')
            
            for selected in selected_colors:
                selected_lab = rgb_to_lab(selected)
                distance = np.linalg.norm(candidate_lab - selected_lab)
                min_distance = min(min_distance, distance)
            
            if min_distance > best_min_distance:
                best_min_distance = min_distance
                best_color = candidate
                best_idx = idx
        
        if best_color is not None:
            selected_colors.append(best_color)
            remaining_colors.pop(best_idx)
        else:
            break
    
    # Optionally enhance contrast by adjusting colors
    if enhance_contrast:
        enhanced_colors = []
        for color in selected_colors:
            # Convert to HSV for easier manipulation
            hsv = colorsys.rgb_to_hsv(color[0]/255, color[1]/255, color[2]/255)
            h, s, v = hsv
            
            # Enhance saturation and push values toward extremes
            s = min(1.0, s * 1.2)  # Boost saturation
            if v < 0.5:
                v = max(0.05, v * 0.8)  # Make dark colors darker
            else:
                v = min(0.95, v * 1.1)  # Make light colors lighter
            
            enhanced_rgb = colorsys.hsv_to_rgb(h, s, v)
            enhanced_colors.append(tuple(int(c * 255) for c in enhanced_rgb))
        
        selected_colors = enhanced_colors
    
    return np.array(selected_colors)


def contrast_aware_color_selection(original_rgb, palette, neighbor_colors, contrast_weight=0.5):
    """
    Select color considering both color accuracy and contrast with neighbors.
    """
    if not neighbor_colors:
        # No neighbors, just pick closest color
        rgb_arr = np.array(original_rgb)
        diffs = np.linalg.norm(palette - rgb_arr, axis=1)
        return palette[np.argmin(diffs)]
    
    # Calculate average neighbor color
    avg_neighbor = np.mean(neighbor_colors, axis=0)
    
    best_color = None
    best_score = -1
    
    for color in palette:
        # Color accuracy score (inverse of distance to original)
        color_distance = np.linalg.norm(np.array(color) - np.array(original_rgb))
        accuracy_score = 1.0 / (1.0 + color_distance / 255.0)
        
        # Contrast score with average neighbor
        contrast_ratio = calculate_contrast_ratio(color, avg_neighbor)
        contrast_score = min(contrast_ratio / 7.0, 1.0)  # Normalize, cap at 1.0
        
        # Combined score
        total_score = (1 - contrast_weight) * accuracy_score + contrast_weight * contrast_score
        
        if total_score > best_score:
            best_score = total_score
            best_color = color
    
    return best_color


def get_hex_neighbors(row, col, rows, cols):
    """Get the 6 neighboring hex coordinates for a given hex position."""
    neighbors = []
    
    if row % 2 == 0:  # even row
        potential_neighbors = [
            (row - 1, col - 1), (row - 1, col),
            (row, col - 1), (row, col + 1),
            (row + 1, col - 1), (row + 1, col)
        ]
    else:  # odd row
        potential_neighbors = [
            (row - 1, col), (row - 1, col + 1),
            (row, col - 1), (row, col + 1),
            (row + 1, col), (row + 1, col + 1)
        ]
    
    for r, c in potential_neighbors:
        if 0 <= r < rows and 0 <= c < cols:
            neighbors.append((r, c))
    
    return neighbors


def image_to_hex_tiles_contrast_based(input_path, output_path, hex_size=20, 
                                     n_palette_colors=12, contrast_weight=0.5,
                                     smoothing_passes=2, enhance_palette_contrast=True):
    """
    Convert image to hex tiles using a contrast-optimized color palette.
    
    Args:
        input_path (str): Path to input image
        output_path (str): Path to save output
        hex_size (int): Size of hexagons
        n_palette_colors (int): Number of colors in palette
        contrast_weight (float): How much to favor contrast vs color accuracy (0.0-1.0)
        smoothing_passes (int): Number of neighbor-aware smoothing passes
        enhance_palette_contrast (bool): Whether to enhance palette contrast
    """
    # Generate contrast-optimized palette from the image
    print(f"Generating contrast-optimized palette with {n_palette_colors} colors...")
    palette = generate_contrast_palette(input_path, n_palette_colors, enhance_palette_contrast)
    
    # Load image
    img = Image.open(input_path).convert("RGB")
    w, h = img.size
    img_np = np.array(img)

    # Calculate hex grid
    hex_height = 2 * hex_size
    hex_width = np.sqrt(3) * hex_size
    vert_step = 0.75 * hex_height

    rows = int(h / vert_step) + 2
    cols = int(w / hex_width) + 2

    # First pass: sample original colors
    hex_data = {}
    
    for row in range(rows):
        for col in range(cols):
            cx = col * hex_width
            cy = row * vert_step
            
            if row % 2 == 1:
                cx += hex_width / 2
            
            if cx >= w or cy >= h:
                continue
            
            ix = int(min(cx, w - 1))
            iy = int(min(cy, h - 1))
            original_rgb = tuple(img_np[iy, ix])
            
            # Initial color selection (closest color)
            rgb_arr = np.array(original_rgb)
            diffs = np.linalg.norm(palette - rgb_arr, axis=1)
            initial_color = palette[np.argmin(diffs)]
            
            hex_data[(row, col)] = {
                'center': (cx, cy),
                'original_rgb': original_rgb,
                'final_color': initial_color
            }

    # Apply contrast-aware smoothing passes
    print(f"Applying {smoothing_passes} contrast-aware smoothing passes...")
    for pass_num in range(smoothing_passes):
        new_colors = {}
        
        for (row, col), data in hex_data.items():
            neighbors = get_hex_neighbors(row, col, rows, cols)
            neighbor_colors = []
            
            for nr, nc in neighbors:
                if (nr, nc) in hex_data:
                    neighbor_colors.append(hex_data[(nr, nc)]['final_color'])
            
            # Choose color based on contrast with neighbors
            new_color = contrast_aware_color_selection(
                data['original_rgb'], 
                palette, 
                neighbor_colors, 
                contrast_weight
            )
            new_colors[(row, col)] = new_color
        
        # Update colors for next pass
        for pos, color in new_colors.items():
            hex_data[pos]['final_color'] = color

    # Count color usage
    print("Counting hex tile colors...")
    color_counts = {}
    total_hexes = len(hex_data)
    
    for (row, col), data in hex_data.items():
        color = tuple(data['final_color'])
        color_counts[color] = color_counts.get(color, 0) + 1

    # Draw the result
    print("Rendering hex mosaic...")
    fig, ax = plt.subplots(figsize=(w/50, h/50), dpi=100)
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect('equal')
    ax.axis("off")

    for (row, col), data in hex_data.items():
        cx, cy = data['center']
        color = data['final_color'] / 255.0
        
        hexagon = RegularPolygon(
            (cx, h - cy),
            numVertices=6,
            radius=hex_size,
            orientation=0,
            facecolor=color,
            edgecolor="k",
            linewidth=0.2
        )
        ax.add_patch(hexagon)

    plt.subplots_adjust(0, 0, 1, 1)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Print color usage statistics
    print("\n" + "="*60)
    print("HEX TILE COLOR USAGE STATISTICS")
    print("="*60)
    print(f"Total hex tiles: {total_hexes}")
    print(f"Colors used: {len(color_counts)} out of {len(palette)} available")
    print("-" * 60)
    
    # Sort by usage count (descending)
    sorted_colors = sorted(color_counts.items(), key=lambda x: x[1], reverse=True)
    
    for i, (color, count) in enumerate(sorted_colors, 1):
        percentage = (count / total_hexes) * 100
        rgb_str = f"RGB({color[0]:3d}, {color[1]:3d}, {color[2]:3d})"
        bar_length = int(percentage / 2)  # Scale bar to fit in terminal
        bar = "█" * bar_length + "░" * (50 - bar_length)
        
        print(f"{i:2d}. {rgb_str} │ {count:4d} tiles ({percentage:5.1f}%) │{bar}│")
    
    # Show unused colors if any
    used_colors = set(color_counts.keys())
    palette_colors = set(tuple(color) for color in palette)
    unused_colors = palette_colors - used_colors
    
    if unused_colors:
        print("-" * 60)
        print("UNUSED COLORS:")
        for color in sorted(unused_colors):
            rgb_str = f"RGB({color[0]:3d}, {color[1]:3d}, {color[2]:3d})"
            print(f"    {rgb_str}")
    
    print("="*60)
    
    return palette


def save_palette_preview(palette, output_path):
    """Save a preview of the generated palette."""
    fig, ax = plt.subplots(figsize=(12, 2))
    
    for i, color in enumerate(palette):
        rect = plt.Rectangle((i, 0), 1, 1, facecolor=color/255.0, edgecolor='black')
        ax.add_patch(rect)
        
        # Add RGB values as text
        ax.text(i + 0.5, 0.5, f'{color[0]}\n{color[1]}\n{color[2]}', 
                ha='center', va='center', fontsize=8, 
                color='white' if sum(color) < 384 else 'black')
    
    ax.set_xlim(0, len(palette))
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Generated Contrast-Optimized Palette', fontsize=14, pad=20)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    # Example usage
    print("Creating contrast-based hex mosaic...")
    
    palette = image_to_hex_tiles_contrast_based(
        input_path=args.image_path,
        output_path=args.output_path,
        hex_size=args.hex_size,
        n_palette_colors=args.n_colors,
        contrast_weight=args.contrast_weight,
        smoothing_passes=args.smoothing_passes,
        enhance_palette_contrast=args.enhance_contrast
    )
    
    # Save palette preview
    # save_palette_preview(palette, "palette_preview.png")
    
    # # Create a version with less contrast emphasis for comparison
    # print("Creating balanced version...")
    # image_to_hex_tiles_contrast_based(
    #     input_path="input.png",
    #     output_path="output_balanced.png",
    #     hex_size=20,
    #     n_palette_colors=16,
    #     contrast_weight=0.3,  # Less contrast emphasis
    #     smoothing_passes=2,
    #     enhance_palette_contrast=False
    # )
    
    print("Done! Check output_contrast.png, output_balanced.png, and palette_preview.png")