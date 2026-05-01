# Image Processing: Cartoon and Comic-Book Style Transformation
**Team Members:**
* Omar Abdelhamid Yehia El-Adly
* Abdelrahman Mohamed El-Shamy



```python
import cv2
import numpy as np
from typing import Tuple, Dict
from skimage.metrics import structural_similarity as ssim

class Cartoonizer:
    """
    Encapsulates the image transformation pipeline.
    Expects BGR image input from OpenCV.
    """
    def __init__(self, input_path: str):
        self.original_image: np.ndarray = cv2.imread(input_path)
        if self.original_image is None:
            raise ValueError(f"Failed to load image at: {input_path}")

        self.smoothed_image: np.ndarray = self.original_image.copy()
        self.gray_data: np.ndarray = np.zeros_like(self.original_image[:, :, 0])
        self.edge_mask: np.ndarray = np.zeros_like(self.original_image[:, :, 0])
        self.quantized_image: np.ndarray = np.zeros_like(self.original_image)
        self.final_output: np.ndarray = np.zeros_like(self.original_image)


    def apply_median_filter(self, kernel_size: int = 5) -> None:
        """Removes salt-and-pepper noise."""
        self.smoothed_image = cv2.medianBlur(self.smoothed_image, kernel_size)

    def apply_bilateral_filter(self, d: int = 9, sigma_color: float = 75.0, sigma_space: float = 75.0) -> None:
        """Smooths textures while preserving edge structures."""
        self.smoothed_image = cv2.bilateralFilter(
            self.smoothed_image, d, sigma_color, sigma_space
        )


    def compute_grayscale_fast(self) -> None:
        """
        Computes luminance using exact weighted formula:
        I_gray = 0.3*R + 0.59*G + 0.11*B
        Note: OpenCV reads in BGR format.
        """
        b, g, r = cv2.split(self.smoothed_image)

        gray_float = (0.11 * b.astype(np.float32) +
                      0.59 * g.astype(np.float32) +
                      0.30 * r.astype(np.float32))
        self.gray_data = np.clip(gray_float, 0, 255).astype(np.uint8)

    def extract_edges_canny(self, t1: int = 100, t2: int = 200) -> np.ndarray:
        edges = cv2.Canny(self.gray_data, t1, t2)
        return cv2.bitwise_not(edges)

    def extract_edges_sobel(self, ksize: int = 3, threshold: int = 50) -> np.ndarray:
        grad_x = cv2.Sobel(self.gray_data, cv2.CV_64F, 1, 0, ksize=ksize)
        grad_y = cv2.Sobel(self.gray_data, cv2.CV_64F, 0, 1, ksize=ksize)
        magnitude = cv2.magnitude(grad_x, grad_y)
        magnitude = np.uint8(np.clip(magnitude, 0, 255))
        _, mask = cv2.threshold(magnitude, threshold, 255, cv2.THRESH_BINARY_INV)
        return mask

    def extract_edges_laplacian(self, ksize: int = 3, threshold: int = 50) -> np.ndarray:
        laplacian = cv2.Laplacian(self.gray_data, cv2.CV_64F, ksize=ksize)
        abs_laplacian = np.uint8(np.absolute(laplacian))
        _, mask = cv2.threshold(abs_laplacian, threshold, 255, cv2.THRESH_BINARY_INV)
        return mask

    def set_edge_mask(self, mask: np.ndarray) -> None:
        self.edge_mask = mask


    def quantize_colors(self, k: int = 8, attempts: int = 10) -> None:
        """Applies K-means clustering to RGB data."""
        data = self.smoothed_image.reshape((-1, 3)).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)

        _, labels, centers = cv2.kmeans(
            data, k, None, criteria, attempts, cv2.KMEANS_PP_CENTERS
        )

        centers = np.uint8(centers)
        quantized_data = centers[labels.flatten()]
        self.quantized_image = quantized_data.reshape(self.smoothed_image.shape)


    def composite(self) -> np.ndarray:
        """
        I_cartoon(p) = I_quant(p) * (E(p) / 255)
        """
        mask_3ch = cv2.cvtColor(self.edge_mask, cv2.COLOR_GRAY2BGR)

        quant_float = self.quantized_image.astype(np.float32)
        mask_float = mask_3ch.astype(np.float32) / 255.0

        output_float = quant_float * mask_float
        self.final_output = np.clip(output_float, 0, 255).astype(np.uint8)
        return self.final_output
```


```python
import matplotlib.pyplot as plt

def show_images(images: list, titles: list, figsize=(15, 10)):
    n = len(images)
    plt.figure(figsize=figsize)
    for i in range(n):
        plt.subplot(1, n, i + 1)
        if len(images[i].shape) == 3:
            plt.imshow(cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB))
        else:
            plt.imshow(images[i], cmap='gray', vmin=0, vmax=255)
        plt.title(titles[i])
        plt.axis('off')
    plt.tight_layout()
    plt.show()

```


```python
processor = Cartoonizer('Football_Noise.bmp') # Swap with Football_noise.bmp to test noise reduction

processor.apply_median_filter(kernel_size=5)
processor.apply_bilateral_filter(d=9, sigma_color=75.0, sigma_space=75.0)

processor.compute_grayscale_fast()
canny_edges = processor.extract_edges_canny(t1=80, t2=150)
sobel_edges = processor.extract_edges_sobel(ksize=3, threshold=60)
lap_edges = processor.extract_edges_laplacian(ksize=3, threshold=40)

show_images([canny_edges, sobel_edges, lap_edges],
            ["Canny Mask", "Sobel Mask", "Laplacian Mask"])

processor.set_edge_mask(sobel_edges)

processor.quantize_colors(k=8)

final_cartoon = processor.composite()

show_images([processor.original_image, processor.smoothed_image,
             processor.quantized_image, final_cartoon],
            ["Original", "Smoothed (S1)", "Quantized (S3)", "Final Cartoon (S4)"])
```


    
![png](assets/output_3_0.png)
    



    
![png](assets/output_3_1.png)
    



```python
def calculate_histogram_correlation(img1: np.ndarray, img2: np.ndarray) -> float:
    """Calculates correlation between the histograms of two images."""
    hist1 = cv2.calcHist([img1], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
    hist2 = cv2.calcHist([img2], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
    cv2.normalize(hist1, hist1, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    cv2.normalize(hist2, hist2, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)

def calculate_edge_preservation_ratio(original: np.ndarray, processed: np.ndarray) -> float:
    """Approximates EPR using Canny edge overlap."""
    gray_orig = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    gray_proc = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)

    edges_orig = cv2.Canny(gray_orig, 100, 200)
    edges_proc = cv2.Canny(gray_proc, 100, 200)

    intersection = cv2.bitwise_and(edges_orig, edges_proc)
    orig_edge_count = np.count_nonzero(edges_orig)

    if orig_edge_count == 0:
        return 0.0
    return np.count_nonzero(intersection) / orig_edge_count

orig = processor.original_image
out = processor.final_output

ssim_score = ssim(orig, out, channel_axis=2)
hist_corr = calculate_histogram_correlation(orig, out)
epr_score = calculate_edge_preservation_ratio(orig, out)

print(f"SSIM: {ssim_score:.4f}")
print(f"Histogram Correlation: {hist_corr:.4f}")
print(f"Edge Preservation Ratio: {epr_score:.4f}")
```

    SSIM: 0.1486
    Histogram Correlation: 0.8382
    Edge Preservation Ratio: 0.0249



```python
import matplotlib.pyplot as plt

def plot_color_histograms(img1: np.ndarray, img2: np.ndarray, title1: str, title2: str):
    """Plots RGB histograms for two images side-by-side."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = ('b', 'g', 'r')

    for i, color in enumerate(colors):
        hist1 = cv2.calcHist([img1], [i], None, [256], [0, 256])
        axes[0].plot(hist1, color=color, alpha=0.7)
        axes[0].set_xlim([0, 256])

        hist2 = cv2.calcHist([img2], [i], None, [256], [0, 256])
        axes[1].plot(hist2, color=color, alpha=0.7)
        axes[1].set_xlim([0, 256])

    axes[0].set_title(title1)
    axes[0].set_xlabel('Pixel Intensity')
    axes[0].set_ylabel('Frequency')

    axes[1].set_title(title2)
    axes[1].set_xlabel('Pixel Intensity')

    plt.tight_layout()
    plt.show()

plot_color_histograms(processor.original_image, processor.final_output,
                      "Original Image Histogram", "Quantized & Edged Histogram")
```


    
![png](assets/output_5_0.png)
    



```python
from mpl_toolkits.mplot3d import Axes3D

def plot_kmeans_3d(image: np.ndarray, k: int = 8, sample_size: int = 5000):
    """Plots a 3D scatter of image pixels and K-means centroids."""
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pixels = img_rgb.reshape((-1, 3)).astype(np.float32)

    np.random.shuffle(pixels)
    sampled_pixels = pixels[:sample_size]

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centroids = cv2.kmeans(sampled_pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    colors = sampled_pixels / 255.0
    ax.scatter(sampled_pixels[:, 0], sampled_pixels[:, 1], sampled_pixels[:, 2],
               c=colors, marker='.', alpha=0.2)

    centroid_colors = centroids / 255.0
    ax.scatter(centroids[:, 0], centroids[:, 1], centroids[:, 2],
               c=centroid_colors, marker='X', s=200, edgecolors='k', linewidths=2)

    ax.set_xlabel('Red')
    ax.set_ylabel('Green')
    ax.set_zlabel('Blue')
    ax.set_title(f'RGB Color Space and K-Means Centroids (K={k})')
    plt.show()

plot_kmeans_3d(processor.smoothed_image, k=8)
```


    
![png](assets/output_6_0.png)
    



```python
def plot_elbow_method(image: np.ndarray, max_k: int = 15):
    """Calculates WCSS for K=2 to max_k and plots the Elbow curve."""
    pixels = image.reshape((-1, 3)).astype(np.float32)

    np.random.shuffle(pixels)
    sampled_pixels = pixels[:10000]

    wcss = []
    k_values = range(2, max_k + 1)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)

    for k in k_values:
        ret, _, _ = cv2.kmeans(sampled_pixels, k, None, criteria, 5, cv2.KMEANS_RANDOM_CENTERS)
        wcss.append(ret)

    plt.figure(figsize=(8, 5))
    plt.plot(k_values, wcss, 'bo-', linewidth=2)
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Within-Cluster Sum of Squares (WCSS)')
    plt.title('Elbow Method For Optimal K')
    plt.xticks(k_values)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.show()


plot_elbow_method(processor.smoothed_image, max_k=15)
```


    
![png](assets/output_7_0.png)
    



```python
import torch
import cv2
from PIL import Image
import matplotlib.pyplot as plt

def generate_animegan_styles_and_compare(original_bgr: np.ndarray, task1_bgr: np.ndarray) -> None:
    """
    Applies AnimeGANv2 styles to the input image and plots them against
    the original image and the Task 1 classic CV pipeline output.
    """
    original_rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)
    task1_rgb = cv2.cvtColor(task1_bgr, cv2.COLOR_BGR2RGB)
    input_pil = Image.fromarray(original_rgb)

    available_styles = ['celeba_distill', 'face_paint_512_v1', 'face_paint_512_v2', 'paprika']
    task2_results = {}

    print("Initializing PyTorch Hub and downloading face2paint utility...")
    try:
        face2paint = torch.hub.load("bryandlee/animegan2-pytorch:main", "face2paint", size=512)

        for style in available_styles:
            print(f"Loading AnimeGANv2 model: {style}...")
            model = torch.hub.load(
                "bryandlee/animegan2-pytorch:main",
                "generator",
                pretrained=style,
                verbose=False
            ).eval()

            styled_image = face2paint(model, input_pil)
            task2_results[style] = styled_image

    except Exception as e:
        print(f"Error loading PyTorch Hub models: {e}")
        return

    num_plots = 2 + len(available_styles)
    fig, axes = plt.subplots(1, num_plots, figsize=(24, 6))

    axes[0].imshow(original_rgb)
    axes[0].set_title("Original Image")
    axes[0].axis('off')

    axes[1].imshow(task1_rgb)
    axes[1].set_title("Task 1: Classic CV Pipeline")
    axes[1].axis('off')

    for idx, style in enumerate(available_styles):
        axes[idx + 2].imshow(task2_results[style])
        axes[idx + 2].set_title(f"Task 2: {style}")
        axes[idx + 2].axis('off')

    plt.tight_layout()
    plt.show()

generate_animegan_styles_and_compare(processor.original_image, processor.final_output)
```

    Initializing PyTorch Hub and downloading face2paint utility...
    Downloading: "https://github.com/bryandlee/animegan2-pytorch/zipball/main" to /root/.cache/torch/hub/main.zip


    /usr/local/lib/python3.12/dist-packages/torch/hub.py:247: UserWarning: You are about to download and run code from an untrusted repository. In a future release, this won't be allowed. To add the repository to your trusted list, change the command to load(..., trust_repo=False) and a command prompt will appear asking for an explicit confirmation of trust, or load(..., trust_repo=True), which will assume that the prompt is to be answered with 'yes'. You can also use load(..., trust_repo='check') which will only prompt for confirmation if the repo is not already trusted. This will eventually be the default behaviour
      _check_repo_is_trusted(


    Loading AnimeGANv2 model: celeba_distill...
    Downloading: "https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/celeba_distill.pt" to /root/.cache/torch/hub/checkpoints/celeba_distill.pt


    100%|██████████| 8.20M/8.20M [00:00<00:00, 92.5MB/s]


    Loading AnimeGANv2 model: face_paint_512_v1...
    Downloading: "https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/face_paint_512_v1.pt" to /root/.cache/torch/hub/checkpoints/face_paint_512_v1.pt


    100%|██████████| 8.20M/8.20M [00:00<00:00, 56.9MB/s]


    Loading AnimeGANv2 model: face_paint_512_v2...
    Downloading: "https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/face_paint_512_v2.pt" to /root/.cache/torch/hub/checkpoints/face_paint_512_v2.pt


    100%|██████████| 8.20M/8.20M [00:00<00:00, 108MB/s]


    Loading AnimeGANv2 model: paprika...
    Downloading: "https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/paprika.pt" to /root/.cache/torch/hub/checkpoints/paprika.pt


    100%|██████████| 8.20M/8.20M [00:00<00:00, 93.5MB/s]



    
![png](assets/output_8_10.png)
    


# Project Report

### 1. Output Images and Hyperparameters
* **Median Filter:** `ksize = 5`
* **Bilateral Filter:** `d = 9`, `sigmaColor = 75`, `sigmaSpace = 75`
* **Canny Edge Thresholds:** `t1 = 80`, `t2 = 150`
* **K-Means:** `k = 8`, `attempts = 10`

### 2. Hyperparameter Effects
* **Median `ksize`:** Controls the area used to compute the median. Larger values aggressively remove noise (beneficial for `Football_noise.bmp`) but can distort valid geometric boundaries.
* **Bilateral `sigmaColor` / `sigmaSpace`:** Higher `sigmaColor` causes the filter to mix a wider range of colors, increasing the "flatness" of regions. Higher `sigmaSpace` increases the physical distance pixels can influence each other.
* **Edge Thresholds (Canny):** Higher thresholds result in fewer, bolder edge lines (better for comic styles). Lower thresholds capture micro-textures, cluttering the final output with spurious black pixels.
* **K-Means `k`:** Determines the strict limit of the color palette.

### 3. K-Means and Artistic Style
K-means fundamentally dictates the "shading" of the cartoon. A standard photograph features continuous color gradients for lighting and shadows. By mapping RGB data to $K$ spatial centroids, K-means forces continuous gradients into discrete color bands.
* A low $K$ (e.g., 4-6) forces high-contrast, posterized lighting indicative of retro pop-art or screen-printed comics.
* A higher $K$ (e.g., 16-20) mimics a digitally painted or modern 3D-animated aesthetic with softer shading transitions.

### 4. Determining the Optimal K Value
The optimal $K$ can be derived analytically using the **Elbow Method** on the Within-Cluster Sum of Squares (WCSS). By plotting the WCSS against various $K$ values, the "elbow" of the curve indicates the point of diminishing returns, representing the optimal balance between color accuracy and necessary quantization. Alternatively, the **Silhouette Score** can measure intra-cluster cohesion versus inter-cluster separation to find the most mathematically distinct color palette.

### 5. Visual Comparison (Edge Detectors)
* **Canny:** Produces thin, continuous, and connected lines. Ideal for the clean "inking" outline of a comic book.
* **Sobel:** Highly directional and produces thicker, sometimes doubled lines. Prone to missing edges not aligned with the specific kernel derivative ($X$ or $Y$).
* **Laplacian:** Highly sensitive to noise. Often produces noisy, disconnected point-clouds rather than clean, continuous artistic outlines, making it less suitable unless the image is heavily blurred beforehand.

