import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt


st.set_page_config(page_title="Gonzalez DIP Lab", layout="wide")


IMAGE_PATHS = {
    "Image Negative": "images/DIP3E_Original_Images_CH03/imagenegative.tif",
    "Binary Thresholding": "images/DIP3E_Original_Images_CH01/binarization.tif",
    "Power-Law Transformation": "images/DIP3E_Original_Images_CH03/Fig0316(1)(top_left).tif",
    "Contrast Stretching": "images/DIP3E_Original_Images_CH03/Fig0316(1)(top_left).tif",
    "Bit-plane Slicing": "images/DIP3E_Original_Images_CH03/bitplane.tif",
    "Zooming": "images/DIP3E_Original_Images_CH02/Fig0222(a)(face).tif",
    "Shrinking": "images/DIP3E_Original_Images_CH02/Fig0222(a)(face).tif",
    "Mirror Image": "images/DIP3E_Original_Images_CH02/Fig0222(a)(face).tif",
    "Vertical Mirror": "images/DIP3E_Original_Images_CH02/Fig0222(a)(face).tif",
    "Cropped": "images/DIP3E_Original_Images_CH02/Fig0222(a)(face).tif",
    "Box Filter": "images/DIP3E_Original_Images_CH02/filter.tif",
    "Weighted Filter": "images/DIP3E_Original_Images_CH02/filter.tif",
    "Median Filter": "images/DIP3E_Original_Images_CH03/medianNoise.tif",
    "Low Pass Filter": "images/DIP3E_Original_Images_CH02/filter.tif",
    "High Pass Filter": "images/DIP3E_Original_Images_CH02/filter.tif",
    "Butterworth & Gaussian Filters": "images/DIP3E_Original_Images_CH02/filter.tif",
    "FFT & IFFT": "images/DIP3E_Original_Images_CH02/filter.tif",
    "Derivatives": "images/DIP3E_Original_Images_CH03/spine.tif",
    "Directional Derivatives": "images/DIP3E_Original_Images_CH03/spine.tif",
    "Histogram Equalization": [
        'images/DIP3E_Original_Images_CH03/Fig0316(4)(bottom_left).tif',
        'images/DIP3E_Original_Images_CH03/Fig0309(a)(washed_out_aerial_image).tif',
        'images/DIP3E_Original_Images_CH03/Fig0316(2)(2nd_from_top).tif',
        'images/DIP3E_Original_Images_CH03/Fig0320(3)(third_from_top).tif'
    ]
}

HIST_LABELS = ['Dark', 'Bright', 'Low Contrast', 'High Contrast']

# --- 3. IMAGE PROCESSING FUNCTIONS ---

def get_image_negative(img):
   
    return 255 - img

def get_static_binarization(img):
   
    _, thresh_low = cv2.threshold(img, 50, 255, cv2.THRESH_BINARY)
    _, thresh_mid = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    _, thresh_high = cv2.threshold(img, 200, 255, cv2.THRESH_BINARY)

    titles = ['Original Grayscale', 'Low Threshold (T=50)', 
              'Medium Threshold (T=127)', 'High Threshold (T=200)']
    images = [img, thresh_low, thresh_mid, thresh_high]

    fig = plt.figure(figsize=(14, 8))
    for i in range(4):
        ax = fig.add_subplot(2, 2, i+1)
        ax.imshow(images[i], cmap='gray')
        ax.set_title(titles[i])
        ax.axis('off')

    plt.tight_layout()
    return fig

def equalize_four_images(image_paths, titles):
    
    fig = plt.figure(figsize=(16, 18))
    gs = fig.add_gridspec(8, 2, width_ratios=[2, 1])
    for i in range(4):
        img = cv2.imread(image_paths[i], 0)
        if img is None: 
            continue
        
        eq = cv2.equalizeHist(img)
        row = i * 2
        
        ax1 = fig.add_subplot(gs[row, 0]); ax1.imshow(img, cmap='gray', vmin=0, vmax=255); ax1.set_title(f'Original: {titles[i]}'); ax1.axis('off')
        ax2 = fig.add_subplot(gs[row, 1]); ax2.hist(img.ravel(), bins=256, range=[0, 256], color='gray')
        ax3 = fig.add_subplot(gs[row + 1, 0]); ax3.imshow(eq, cmap='gray', vmin=0, vmax=255); ax3.set_title(f'Equalized: {titles[i]}', fontweight='bold'); ax3.axis('off')
        ax4 = fig.add_subplot(gs[row + 1, 1]); ax4.hist(eq.ravel(), bins=256, range=[0, 256], color='black')
        
    plt.tight_layout()
    return fig

def get_power_law_grid(img, c=1.0):
    
    img_normalized = img / 255.0
    gamma_values = [0.2, 0.5, 1.0, 2.5, 5.0]
    processed_images = []

    for gamma in gamma_values:
        s = c * (img_normalized ** gamma)
        s_scaled = np.clip(s * 255, 0, 255).astype(np.uint8)
        processed_images.append(s_scaled)

    fig = plt.figure(figsize=(15, 8))
    
    ax = fig.add_subplot(2, 3, 1)
    ax.imshow(img, cmap='gray', vmin=0, vmax=255)
    ax.set_title('Original Image')
    ax.axis('off')

    for i in range(5):
        ax = fig.add_subplot(2, 3, i+2)
        ax.imshow(processed_images[i], cmap='gray', vmin=0, vmax=255)
        # Note: double backslash used here so Python doesn't get confused by the LaTeX \gamma
        ax.set_title(f'Gamma ($\\gamma$) = {gamma_values[i]}')
        ax.axis('off')

    plt.tight_layout()
    return fig

def get_contrast_stretching_grid(img):
    # Calculate min and max
    r_min = np.min(img)
    r_max = np.max(img)
    
    # Avoid division by zero if the image is completely flat
    if r_max == r_min:
        stretched_img = img
    else:
        stretched_img = ((img - r_min) / (r_max - r_min)) * 255
        stretched_img = np.uint8(stretched_img)

    # Create the Figure
    fig = plt.figure(figsize=(12, 10))

    # 1. Original Image
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.imshow(img, cmap='gray', vmin=0, vmax=255)
    ax1.set_title('Original Low-Contrast Image')
    ax1.axis('off')

    # 2. Stretched Image
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.imshow(stretched_img, cmap='gray', vmin=0, vmax=255)
    ax2.set_title('Contrast Stretched Image')
    ax2.axis('off')

    # 3. Original Histogram
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.hist(img.ravel(), bins=256, range=[0, 256], color='gray')
    ax3.set_title(f'Original Histogram (Min={r_min}, Max={r_max})')
    ax3.set_xlabel('Pixel Intensity')
    ax3.set_ylabel('Number of Pixels')
    ax3.set_xlim([0, 256])

    # 4. Stretched Histogram
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.hist(stretched_img.ravel(), bins=256, range=[0, 256], color='black')
    ax4.set_title('Stretched Histogram (Spread out)')
    ax4.set_xlabel('Pixel Intensity')
    ax4.set_ylabel('Number of Pixels')
    ax4.set_xlim([0, 256])

    plt.tight_layout()
    return fig

def get_bitplane_slicing_grid(img):
    # Returns a Matplotlib Figure (grid of 9 images)
    fig = plt.figure(figsize=(12, 10))
    
    # 1. Original Image
    ax = fig.add_subplot(3, 3, 1)
    ax.imshow(img, cmap='gray', vmin=0, vmax=255)
    ax.set_title('Original Image')
    ax.axis('off')

    # 2. The 8 Bit-Planes
    for i in range(8):
        # Create a mask with a 1 in the i-th position
        mask = 1 << i
        # Use bitwise AND to extract just that bit
        extracted_bit = img & mask
        # Scale to 0 and 255 for proper display
        bit_plane_display = (extracted_bit > 0).astype(np.uint8) * 255
        
        ax = fig.add_subplot(3, 3, i + 2) 
        
        # Add informative titles
        if i == 0:
            title = 'Plane 0 (LSB - Noise)'
        elif i == 7:
            title = 'Plane 7 (MSB - Structure)'
        else:
            title = f'Plane {i}'
            
        ax.imshow(bit_plane_display, cmap='gray', vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis('off')

    plt.tight_layout()
    return fig

def get_zoomed_image_grid(img):
    zoomed_img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    fig = plt.figure(figsize=(12, 6))
    
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(img, cmap='gray', vmin=0, vmax=255)
    ax1.set_title(f'Original Image ({img.shape[1]}x{img.shape[0]})')
    ax1.axis('off')

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.imshow(zoomed_img, cmap='gray', vmin=0, vmax=255)
    ax2.set_title(f'Zoomed Image ({zoomed_img.shape[1]}x{zoomed_img.shape[0]})')
    ax2.axis('off')

    plt.tight_layout()
    return fig

def get_shrinking_image_grid(img):
    shrunk_nearest = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)
    shrunk_area = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    
    fig = plt.figure(figsize=(14, 6))

    ax1 = fig.add_subplot(1, 3, 1)
    ax1.imshow(img, cmap='gray', vmin=0, vmax=255)
    ax1.set_title(f'Original ({img.shape[1]}x{img.shape[0]})')
    ax1.axis('off')

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.imshow(shrunk_nearest, cmap='gray', vmin=0, vmax=255)
    ax2.set_title(f'Nearest Shrink ({shrunk_nearest.shape[1]}x{shrunk_nearest.shape[0]})')
    ax2.axis('off')
    
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.imshow(shrunk_area, cmap='gray', vmin=0, vmax=255)
    ax3.set_title(f'Area Shrink ({shrunk_area.shape[1]}x{shrunk_area.shape[0]})')
    ax3.axis('off')

    plt.tight_layout()
    return fig

def get_mirror_image_grid(img):
    mirror_horizontal = cv2.flip(img, 1)
    mirror_vertical = cv2.flip(img, 0)
    mirror_both = cv2.flip(img, -1)

    fig = plt.figure(figsize=(10, 10))

    ax1 = fig.add_subplot(2, 2, 1)
    ax1.imshow(img, cmap='gray', vmin=0, vmax=255)
    ax1.set_title('Original Image')
    ax1.axis('off')

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.imshow(mirror_horizontal, cmap='gray', vmin=0, vmax=255)
    ax2.set_title('Horizontal Mirror')
    ax2.axis('off')

    ax3 = fig.add_subplot(2, 2, 3)
    ax3.imshow(mirror_vertical, cmap='gray', vmin=0, vmax=255)
    ax3.set_title('Vertical Mirror')
    ax3.axis('off')

    ax4 = fig.add_subplot(2, 2, 4)
    ax4.imshow(mirror_both, cmap='gray', vmin=0, vmax=255)
    ax4.set_title('Both (Horizontal & Vertical)')
    ax4.axis('off')

    plt.tight_layout()
    return fig

def get_vertical_mirror_grid(img):
    mirror_vertical = cv2.flip(img, 0)

    fig = plt.figure(figsize=(12, 6))

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(img, cmap='gray', vmin=0, vmax=255)
    ax1.set_title('Original Image')
    ax1.axis('off')

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.imshow(mirror_vertical, cmap='gray', vmin=0, vmax=255)
    ax2.set_title('Vertical Mirror')
    ax2.axis('off')

    plt.tight_layout()
    return fig

def get_cropped_image_grid(img):
    height, width = img.shape
    
    start_y = int(height * 0.2)
    end_y = int(height * 0.8)
    start_x = int(width * 0.2)
    end_x = int(width * 0.8)
    
    cropped_img = img[start_y:end_y, start_x:end_x]
    
    fig = plt.figure(figsize=(12, 6))

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(img, cmap='gray', vmin=0, vmax=255)
    ax1.set_title(f'Original Image ({width}x{height})')
    ax1.axis('off')

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.imshow(cropped_img, cmap='gray', vmin=0, vmax=255)
    ax2.set_title(f'Cropped Image ({cropped_img.shape[1]}x{cropped_img.shape[0]})')
    ax2.axis('off')

    plt.tight_layout()
    return fig

def get_box_filter_grid(img):
    blur_light = cv2.blur(img, (3, 3))
    blur_medium = cv2.blur(img, (11, 11))
    blur_heavy = cv2.blur(img, (25, 25))

    fig = plt.figure(figsize=(14, 12))
    
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.imshow(img, cmap='gray')
    ax1.set_title('Original Image', fontsize=14)
    ax1.axis('off')

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.imshow(blur_light, cmap='gray')
    ax2.set_title('Light Blur (3x3 Kernel)', fontsize=14)
    ax2.axis('off')

    ax3 = fig.add_subplot(2, 2, 3)
    ax3.imshow(blur_medium, cmap='gray')
    ax3.set_title('Medium Blur (11x11 Kernel)', fontsize=14)
    ax3.axis('off')

    ax4 = fig.add_subplot(2, 2, 4)
    ax4.imshow(blur_heavy, cmap='gray')
    ax4.set_title('Heavy Blur (25x25 Kernel)', fontsize=14)
    ax4.axis('off')

    plt.tight_layout()
    return fig

def get_weighted_filter_grid(img):
    weighted_mask = np.array([[1, 2, 1],
                              [2, 4, 2],
                              [1, 2, 1]], np.float32)
    weighted_mask = weighted_mask / 16  
    
    weighted_result = cv2.filter2D(img, -1, weighted_mask)

    fig = plt.figure(figsize=(16, 12))
    
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(img, cmap='gray')
    ax1.set_title('Original Image', fontsize=14)
    ax1.axis('off')

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.imshow(weighted_result, cmap='gray')
    ax2.set_title('Weighted Filter (3x3)\nCenter-Heavy Weights', fontsize=14)
    ax2.axis('off')

    plt.tight_layout()
    return fig

def get_median_filter_grid(img):
    denoised_img = cv2.medianBlur(img, 5)

    fig = plt.figure(figsize=(16, 8))
    
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(img, cmap='gray')
    ax1.set_title('Original Image with Noise', fontsize=16)
    ax1.axis('off')

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.imshow(denoised_img, cmap='gray')
    ax2.set_title(' After Median Filter ', fontsize=16)
    ax2.axis('off')

    plt.tight_layout()
    return fig

def apply_ideal_low_pass(img, cutoff):
    dft = np.fft.fft2(img)
    dft_shift = np.fft.fftshift(dft)
    
    rows, cols = img.shape
    crow, ccol = rows // 2 , cols // 2
    mask = np.zeros((rows, cols), np.uint8)
    
    center = [crow, ccol]
    x, y = np.ogrid[:rows, :cols]
    mask_area = (x - center[0])**2 + (y - center[1])**2 <= cutoff**2
    mask[mask_area] = 1

    fshift = dft_shift * mask
    f_ishift = np.fft.ifftshift(fshift)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)
    
    return img_back

def get_low_pass_filter_grid(img):
    spatial_lpf = cv2.blur(img, (5, 5))
    ideal_lpf = apply_ideal_low_pass(img, 30)

    fig = plt.figure(figsize=(16, 12))

    ax1 = fig.add_subplot(2, 2, 1)
    ax1.imshow(img, cmap='gray')
    ax1.set_title('Original Image', fontsize=14)
    ax1.axis('off')

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.imshow(spatial_lpf, cmap='gray')
    ax2.set_title('Spatial LPF (Box Blur)\nSmooth & Clean', fontsize=14)
    ax2.axis('off')

    ax3 = fig.add_subplot(2, 2, 3)
    ax3.imshow(img, cmap='gray')
    ax3.set_title('Original Image', fontsize=14)
    ax3.axis('off')

    ax4 = fig.add_subplot(2, 2, 4)
    ax4.imshow(ideal_lpf, cmap='gray')
    ax4.set_title('Ideal LPF (Frequency Domain)\nNotice the Ringing Ripples', fontsize=14)
    ax4.axis('off')

    plt.tight_layout()
    return fig

def apply_ideal_high_pass(img, cutoff):
    dft = np.fft.fft2(img)
    dft_shift = np.fft.fftshift(dft)
    
    rows, cols = img.shape
    crow, ccol = rows // 2 , cols // 2
    mask = np.ones((rows, cols), np.uint8)
    
    center = [crow, ccol]
    x, y = np.ogrid[:rows, :cols]
    mask_area = (x - center[0])**2 + (y - center[1])**2 <= cutoff**2
    mask[mask_area] = 0 

    fshift = dft_shift * mask
    f_ishift = np.fft.ifftshift(fshift)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)
    
    img_back = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX)
    
    return img_back.astype(np.uint8)

def get_high_pass_filter_grid(img):
    high_pass_result = apply_ideal_high_pass(img, 20)
    
    fig = plt.figure(figsize=(16, 8))

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(img, cmap='gray')
    ax1.set_title('Original Image', fontsize=14)
    ax1.axis('off')

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.imshow(high_pass_result, cmap='gray')
    ax2.set_title('Ideal High Pass Filter (IHPF)\n(Notice Only Edges & High Frequency Components)', fontsize=14)
    ax2.axis('off')

    plt.tight_layout()
    return fig

def get_filters(shape, cutoff, n=2):
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    x, y = np.ogrid[:rows, :cols]
    dist = np.sqrt((x - crow)**2 + (y - ccol)**2)

    butter_lpf = 1 / (1 + (dist / cutoff)**(2 * n))
    gauss_lpf = np.exp(-(dist**2) / (2 * (cutoff**2)))

    return butter_lpf, gauss_lpf

def apply_freq_filter(img, mask):
    dft = np.fft.fft2(img)
    dft_shift = np.fft.fftshift(dft)
    fshift = dft_shift * mask
    f_ishift = np.fft.ifftshift(fshift)
    img_back = np.fft.ifft2(f_ishift)
    return np.abs(img_back)

def get_butterworth_gaussian_filter_grid(img):
    cutoff_val = 30
    butter_mask, gauss_mask = get_filters(img.shape, cutoff_val)
    
    butter_result = apply_freq_filter(img, butter_mask)
    gauss_result = apply_freq_filter(img, gauss_mask)

    fig = plt.figure(figsize=(16, 12))

    ax1 = fig.add_subplot(2, 2, 1)
    ax1.imshow(img, cmap='gray')
    ax1.set_title('Original Image', fontsize=14)
    ax1.axis('off')

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.imshow(butter_result, cmap='gray')
    ax2.set_title('Butterworth Low Pass (n=2)\nSmooth edges, no ringing', fontsize=14)
    ax2.axis('off')

    ax3 = fig.add_subplot(2, 2, 3)
    ax3.imshow(img, cmap='gray')
    ax3.set_title('Original Image', fontsize=14)
    ax3.axis('off')

    ax4 = fig.add_subplot(2, 2, 4)
    ax4.imshow(gauss_result, cmap='gray')
    ax4.set_title('Gaussian Low Pass\nMaximum smoothness', fontsize=14)
    ax4.axis('off')

    plt.tight_layout()
    return fig

def get_fft_grid(img):
    f_transform = np.fft.fft2(img)
    f_shift = np.fft.fftshift(f_transform)

    magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)

    f_ishift = np.fft.ifftshift(f_shift)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)

    fig = plt.figure(figsize=(18, 6))

    ax1 = fig.add_subplot(1, 3, 1)
    ax1.imshow(img, cmap='gray')
    ax1.set_title('Original Image (Spatial Domain)', fontsize=14)
    ax1.axis('off')

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.imshow(magnitude_spectrum, cmap='gray')
    ax2.set_title('FFT Magnitude Spectrum', fontsize=14)
    ax2.axis('off')

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.imshow(img_back, cmap='gray')
    ax3.set_title('Reconstructed Image (IFFT)', fontsize=14)
    ax3.axis('off')

    plt.tight_layout()
    return fig

def get_derivatives_grid(img):
    sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    
    first_derivative = cv2.magnitude(sobelx, sobely)
    second_derivative = cv2.Laplacian(img, cv2.CV_64F)

    first_derivative = np.uint8(np.absolute(first_derivative))
    second_derivative = np.uint8(np.absolute(second_derivative))

    fig = plt.figure(figsize=(16, 12))

    ax1 = fig.add_subplot(2, 2, 1)
    ax1.imshow(img, cmap='gray')
    ax1.set_title('Original Image', fontsize=14)
    ax1.axis('off')

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.imshow(first_derivative, cmap='gray')
    ax2.set_title('First Derivative (Sobel)\nThick Edges, Highlights Transitions', fontsize=14)
    ax2.axis('off')

    ax3 = fig.add_subplot(2, 2, 3)
    ax3.imshow(img, cmap='gray')
    ax3.set_title('Original Image', fontsize=14)
    ax3.axis('off')

    ax4 = fig.add_subplot(2, 2, 4)
    ax4.imshow(second_derivative, cmap='gray')
    ax4.set_title('Second Derivative (Laplacian)\nFine Edges, High Detail', fontsize=14)
    ax4.axis('off')

    plt.tight_layout()
    return fig

def get_directional_derivatives_grid(img):
    sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

    kernel_2nd_x = np.array([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=np.float32)
    kernel_2nd_y = np.array([[0, 1, 0], [0, -2, 0], [0, 1, 0]], dtype=np.float32)
    
    laplacian_x = cv2.filter2D(img, cv2.CV_64F, kernel_2nd_x)
    laplacian_y = cv2.filter2D(img, cv2.CV_64F, kernel_2nd_y)

    outputs = [
        (np.absolute(sobel_x), "First Derivative: Horizontal Filter\n(Detects Vertical Edges)"),
        (np.absolute(sobel_y), "First Derivative: Vertical Filter\n(Detects Horizontal Edges)"),
        (np.absolute(laplacian_x), "Second Derivative: Horizontal Filter"),
        (np.absolute(laplacian_y), "Second Derivative: Vertical Filter")
    ]

    fig = plt.figure(figsize=(16, 20))
    
    for i, (out, title) in enumerate(outputs):
        ax1 = fig.add_subplot(4, 2, i*2 + 1)
        ax1.imshow(img, cmap='gray')
        ax1.set_title("Original", fontsize=12)
        ax1.axis('off')

        ax2 = fig.add_subplot(4, 2, i*2 + 2)
        ax2.imshow(out, cmap='gray')
        ax2.set_title(title, fontsize=14, fontweight='bold')
        ax2.axis('off')

    plt.tight_layout()
    return fig


#dont touch this section
st.sidebar.title("🛠️ DIP Concept Selector")
selected_program = st.sidebar.selectbox("Choose a Concept", list(IMAGE_PATHS.keys()))

st.title(f"Concept: {selected_program}")



result = None
original_img = None

# Step A: Run the chosen function
if selected_program == "Histogram Equalization":
    result = equalize_four_images(IMAGE_PATHS[selected_program], HIST_LABELS)
else:
    # Load single image for all other programs
    path = IMAGE_PATHS[selected_program]
    original_img = cv2.imread(path, 0)
    
    if original_img is None:
        st.error(f"Could not find image at: {path}. Check your folders!")
        st.stop() # Stops the script from running further and crashing
        
    # To add a new program, just add an elif block here:
    if selected_program == "Image Negative":
        result = get_image_negative(original_img)
        
    elif selected_program == "Binary Thresholding":
        result = get_static_binarization(original_img)
    elif selected_program == "Power-Law Transformation":
        result = get_power_law_grid(original_img)
    elif selected_program == "Contrast Stretching":
        result = get_contrast_stretching_grid(original_img)
    elif selected_program == "Bit-plane Slicing":
        result = get_bitplane_slicing_grid(original_img)
    elif selected_program == "Zooming":
        result = get_zoomed_image_grid(original_img)
    elif selected_program == "Shrinking":
        result = get_shrinking_image_grid(original_img)
    elif selected_program == "Mirror Image":
        result = get_mirror_image_grid(original_img)
    elif selected_program == "Vertical Mirror":
        result = get_vertical_mirror_grid(original_img)
    elif selected_program == "Cropped":
        result = get_cropped_image_grid(original_img)
    elif selected_program == "Box Filter":
        result = get_box_filter_grid(original_img)
    elif selected_program == "Weighted Filter":
        result = get_weighted_filter_grid(original_img)
    elif selected_program == "Median Filter":
        result = get_median_filter_grid(original_img)
    elif selected_program == "Low Pass Filter":
        result = get_low_pass_filter_grid(original_img)
    elif selected_program == "High Pass Filter":
        result = get_high_pass_filter_grid(original_img)
    elif selected_program == "Butterworth & Gaussian Filters":
        result = get_butterworth_gaussian_filter_grid(original_img)
    elif selected_program == "FFT & IFFT":
        result = get_fft_grid(original_img)
    elif selected_program == "Derivatives":
        result = get_derivatives_grid(original_img)
    elif selected_program == "Directional Derivatives":
        result = get_directional_derivatives_grid(original_img)


# Step B: The Dynamic Layout Engine
# It automatically figures out how to display whatever your function returned
if result is not None:
    if isinstance(result, plt.Figure):
        # If the result is a Matplotlib grid, display it full width
        st.pyplot(result)
    else:
        # If the result is a single image array, show Original vs Processed side-by-side
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original Image")
            st.image(original_img, use_container_width=True, clamp=True)
        with col2:
            st.subheader("Processed Output")
            st.image(result, use_container_width=True, clamp=True)