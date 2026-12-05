"""Pydantic schemas for AquaGuard-AI API."""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class DetectionItem(BaseModel):
    """Details of an individual detected plastic waste object."""
    class_id: int = Field(..., description="Class index identifier")
    class_name: str = Field(..., description="Human-readable class name ('plastic')")
    confidence: float = Field(..., description="Detection confidence score between 0.0 and 1.0")
    x1: float = Field(..., description="Top-left X bounding coordinate")
    y1: float = Field(..., description="Top-left Y bounding coordinate")
    x2: float = Field(..., description="Bottom-right X bounding coordinate")
    y2: float = Field(..., description="Bottom-right Y bounding coordinate")
    bbox_area: Optional[float] = Field(None, description="Bounding box area in square pixels")
    relative_area: Optional[float] = Field(None, description="Bounding box area relative to image total area [0.0 - 1.0]")
    size_category: Optional[str] = Field(None, description="Geometric size category: 'small', 'medium', 'large'")


class SegmentationDetail(BaseModel):
    """Post-detection ROI segmentation execution summary."""
    success: bool = Field(..., description="Whether classical region segmentation succeeded")
    mask_area: Optional[int] = Field(None, description="Segmented foreground pixel count")
    contour_area: Optional[float] = Field(None, description="Area of principal outer contour")
    mask_path: Optional[str] = Field(None, description="Artifact URL or relative path to binary mask PNG")
    method: Optional[str] = Field(None, description="Segmentation algorithm utilized (e.g. 'otsu_morphology')")
    message: Optional[str] = Field(None, description="Informative status message")


class RegionFeatures(BaseModel):
    """Geometric, shape, and color features extracted from segmented plastic ROI."""
    bbox_width: Optional[float] = Field(None, description="Width of bounding box in pixels")
    bbox_height: Optional[float] = Field(None, description="Height of bounding box in pixels")
    bbox_area: Optional[float] = Field(None, description="Bounding box area in square pixels")
    aspect_ratio: Optional[float] = Field(None, description="Width to height ratio")
    mask_area: Optional[int] = Field(None, description="Count of positive mask pixels")
    contour_area: Optional[float] = Field(None, description="Contour area in square pixels")
    contour_perimeter: Optional[float] = Field(None, description="Contour perimeter in pixels")
    compactness: Optional[float] = Field(None, description="Isoperimetric compactness factor [0.0 - 1.0]")
    extent: Optional[float] = Field(None, description="Ratio of contour area to bounding box area")
    solidity: Optional[float] = Field(None, description="Ratio of contour area to convex hull area")
    mean_color_rgb: Optional[List[float]] = Field(None, description="Average RGB values within segmented region")
    mean_color_hsv: Optional[List[float]] = Field(None, description="Average HSV values within segmented region")


class SegmentationResultItem(BaseModel):
    """Complete detection, segmentation, and extracted features item."""
    detection: DetectionItem = Field(..., description="YOLO object detection metadata")
    segmentation: SegmentationDetail = Field(..., description="Post-detection segmentation outcome")
    features: RegionFeatures = Field(..., description="Extracted numerical features")


class ImageMetadata(BaseModel):
    """Acquisition and structural metadata for input images."""
    width: int = Field(..., description="Image width in pixels")
    height: int = Field(..., description="Image height in pixels")
    channels: int = Field(..., description="Number of color channels")
    format: str = Field(..., description="Image file format (e.g. JPEG, PNG)")
    mode: Optional[str] = Field("RGB", description="PIL color mode")
    file_size_kb: Optional[float] = Field(None, description="File size in kilobytes")
    aspect_ratio: Optional[float] = Field(None, description="Width to height aspect ratio")


class ImagePredictionResponse(BaseModel):
    """Response payload for image inference."""
    status: str = Field("success", description="Execution status")
    source: str = Field(..., description="Original image filename or source identifier")
    image_width: int = Field(..., description="Image width in pixels")
    image_height: int = Field(..., description="Image height in pixels")
    detection_count: int = Field(..., description="Total number of plastic items detected")
    detections: List[DetectionItem] = Field(default_factory=list, description="List of detected objects")
    inference_time_ms: float = Field(..., description="Model inference latency in milliseconds")
    annotated_image_url: Optional[str] = Field(None, description="URL or relative path to annotated result image")
    segmentation_results: Optional[List[Dict[str, Any]]] = Field(None, description="Post-detection ROI segmentation and feature results")
    image_metadata: Optional[Dict[str, Any]] = Field(None, description="Extracted image acquisition and format properties")
    total_processing_time_ms: Optional[float] = Field(None, description="Total request latency including segmentation and features")
    message: Optional[str] = Field(None, description="Informative status or warning message")


class VideoPredictionResponse(BaseModel):
    """Response payload for video inference."""
    status: str = Field("success", description="Execution status")
    frames_processed: int = Field(..., description="Total number of video frames processed")
    total_detections: int = Field(..., description="Cumulative detections across all frames")
    average_inference_time_ms: float = Field(..., description="Average inference latency per frame in ms")
    average_processing_time_ms: float = Field(..., description="Average total processing time per frame in ms")
    total_processing_time_s: float = Field(..., description="Total elapsed pipeline execution duration in seconds")
    processing_fps: float = Field(..., description="Processing throughput in frames per second")
    output_video_url: Optional[str] = Field(None, description="URL or relative path to the annotated video")
    message: Optional[str] = Field(None, description="Informative status or warning message")


class ModelInfoResponse(BaseModel):
    """Model status and verified baseline evaluation metrics."""
    model_name: str = Field("YOLOv8n", description="Model architecture variant")
    training_epochs: int = Field(10, description="Number of training epochs")
    image_size: int = Field(640, description="Input image resolution in pixels")
    device: str = Field("CPU", description="Active inference device")
    precision: float = Field(0.8344, description="Precision score on validation split")
    recall: float = Field(0.6765, description="Recall score on validation split")
    map50: float = Field(0.7941, description="mAP@0.5 score on validation split")
    map50_95: float = Field(0.5490, description="mAP@0.5:0.95 score on validation split")
    metrics_type: str = Field("Baseline Evaluation (10 Epochs)", description="Benchmark status description")
    model_path: str = Field(..., description="Filesystem location of active checkpoint")


class HealthResponse(BaseModel):
    """System health check payload."""
    status: str = Field("healthy", description="Application health status")
    model_loaded: bool = Field(..., description="Indicates whether model checkpoint is present and loadable")
    model_path: str = Field(..., description="Path to active model checkpoint")
    device: str = Field("cpu", description="Configured inference device")
    version: str = Field("1.0.0", description="Application version")


class SampleItem(BaseModel):
    """Pre-packaged sample media asset for quick demo evaluation."""
    id: str = Field(..., description="Unique sample identifier")
    name: str = Field(..., description="Display title of the sample")
    type: str = Field(..., description="Asset type ('image' or 'video')")
    path: str = Field(..., description="Relative filesystem path")
    description: str = Field(..., description="Brief scene summary")


class SamplesResponse(BaseModel):
    """List of available sample media assets."""
    samples: List[SampleItem] = Field(default_factory=list, description="Available sample files")
