import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

def bpdhe(image):
    # Load image and compute histogram, interpolate zero bins, then smooth histogram
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    hist = cv2.calcHist([v], [0], None, [256], [0, 256]).flatten()
    for i in range(1, 255):
        if hist[i] == 0:
            hist[i] = (hist[i-1] + hist[i+1]) / 2
    smoothed_hist = gaussian_filter1d(hist, sigma=1.0762, truncate=4.0)

    # Calculate local maximums of smoothed histogram
    deriv_hist = np.diff(smoothed_hist)
    signs = np.sign(deriv_hist)
    # Remove stray signs (+-+ to +++, -+- to ---) 
    for i in range(1, len(signs) - 1):
        if signs[i-1] == 1 and signs[i] == -1 and signs[i+1] == 1:
            signs[i] = 1
        elif signs[i-1] == -1 and signs[i] == 1 and signs[i+1] == -1:
            signs[i] = -1
    peaks = []
    for i in range(len(signs) - 1):
        if signs[i] == 1 and signs[i+1] == -1:
            peaks.append(i + 1)
            
    # Map each partition to new dynamic ranges
    bounds = np.array([0] + peaks + [255])
    factors = []
    for i in range(len(bounds) - 1):
        start, end = bounds[i], bounds[i+1]
        span = end - start 
        M = np.sum(hist[start : end+1])
        factors.append(span * np.log10(M))
    total_factor = np.sum(factors)
    ranges_len = [int(255.0 * f / total_factor) for f in factors]
    ranges_len[-1] += 255 - sum(ranges_len)
    ranges_cum = np.cumsum([0] + ranges_len)

    # Equalize each partition independently
    lut = np.zeros(256)
    for i in range(len(bounds) - 1):
        start_in, end_in = bounds[i], bounds[i+1]
        start_out, end_out = ranges_cum[i], ranges_cum[i+1]
        sub_hist = hist[start_in : end_in + 1]
        cdf = np.cumsum(sub_hist)
        if cdf[-1] > 0:
            scale = (end_out - start_out) / cdf[-1]
            lut[start_in : end_in + 1] = start_out + cdf * scale
        else:
            lut[start_in : end_in + 1] = start_in

    # Normalize image brightness
    enhanced_v = cv2.LUT(v, lut.astype('uint8'))
    m_i = np.mean(v)
    m_o = np.mean(enhanced_v)
    enhanced_v = enhanced_v * (m_i / m_o)
    enhanced_v = np.clip(enhanced_v, 0, 255).astype('uint8')
    hsi_new = cv2.merge([h, s, enhanced_v])
    return cv2.cvtColor(hsi_new, cv2.COLOR_HSV2RGB)