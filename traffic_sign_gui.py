import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
from ultralytics import YOLO
import os

class TrafficSignDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Traffic Sign Detector - YOLOv8")
        self.root.geometry("1366x768")  # Changed to 1366x768
        self.root.configure(bg='#2c3e50')
        
        # Initialize model
        self.model = None
        self.load_model()
        
        # Image variables
        self.original_image = None
        self.displayed_image = None
        self.image_path = None
        self.photo = None
        
        # Confidence threshold
        self.confidence = 0.3
        
        self.setup_ui()
        
    def load_model(self):
        """Load the YOLOv8 model"""
        try:
            self.model = YOLO('traffic.pt')
            print("Model loaded successfully!")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {e}")
    
    def setup_ui(self):
        """Setup the user interface"""
        # Main container
        main_frame = tk.Frame(self.root, bg='#2c3e50')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)  # Reduced from 20,20 to 15,15
        
        # Title
        title_label = tk.Label(
            main_frame,
            text="🚦 Traffic Sign Detector",
            font=("Arial", 20, "bold"),  # Reduced from 24 to 20
            bg='#2c3e50',
            fg='#ecf0f1'
        )
        title_label.pack(pady=(0, 15))  # Reduced from 20 to 15
        
        # Control panel
        control_frame = tk.Frame(main_frame, bg='#34495e', relief=tk.RAISED, bd=2)
        control_frame.pack(fill=tk.X, pady=(0, 15))  # Reduced from 20 to 15
        
        # Buttons
        button_frame = tk.Frame(control_frame, bg='#34495e')
        button_frame.pack(pady=10)  # Reduced from 15 to 10
        
        # Load Image Button
        self.load_btn = tk.Button(
            button_frame,
            text="📁 Load Image",
            command=self.load_image,
            font=("Arial", 11, "bold"),  # Reduced from 12 to 11
            bg='#3498db',
            fg='white',
            relief=tk.FLAT,
            padx=15,  # Reduced from 20 to 15
            pady=8,   # Reduced from 10 to 8
            cursor='hand2'
        )
        self.load_btn.pack(side=tk.LEFT, padx=10)
        
        # Predict Button
        self.predict_btn = tk.Button(
            button_frame,
            text="🔍 Predict",
            command=self.predict_image,
            font=("Arial", 11, "bold"),  # Reduced from 12 to 11
            bg='#27ae60',
            fg='white',
            relief=tk.FLAT,
            padx=15,  # Reduced from 20 to 15
            pady=8,   # Reduced from 10 to 8
            cursor='hand2',
            state=tk.DISABLED
        )
        self.predict_btn.pack(side=tk.LEFT, padx=10)
        
        # Reset Button
        self.reset_btn = tk.Button(
            button_frame,
            text="🗑️ Clear Image",  # Changed from "🔄 Reset" to "🗑️ Clear Image"
            command=self.reset_image,
            font=("Arial", 11, "bold"),  # Reduced from 12 to 11
            bg='#e74c3c',
            fg='white',
            relief=tk.FLAT,
            padx=15,  # Reduced from 20 to 15
            pady=8,   # Reduced from 10 to 8
            cursor='hand2',
            state=tk.DISABLED
        )
        self.reset_btn.pack(side=tk.LEFT, padx=10)
        
        # Confidence slider
        confidence_frame = tk.Frame(control_frame, bg='#34495e')
        confidence_frame.pack(pady=(0, 10))  # Reduced from 15 to 10
        
        tk.Label(
            confidence_frame,
            text="Confidence Threshold:",
            font=("Arial", 10),
            bg='#34495e',
            fg='#ecf0f1'
        ).pack(side=tk.LEFT, padx=(0, 10))
        
        self.confidence_var = tk.DoubleVar(value=self.confidence)
        self.confidence_slider = tk.Scale(
            confidence_frame,
            from_=0.1,
            to=1.0,
            resolution=0.1,
            orient=tk.HORIZONTAL,
            variable=self.confidence_var,
            bg='#34495e',
            fg='#ecf0f1',
            highlightbackground='#34495e',
            length=200
        )
        self.confidence_slider.pack(side=tk.LEFT)
        
        # Image display area
        image_frame = tk.Frame(main_frame, bg='#34495e', relief=tk.SUNKEN, bd=2)
        image_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))  # Reduced bottom padding from 0 to 10
        
        # Canvas for image display
        self.canvas = tk.Canvas(
            image_frame,
            bg='#34495e',
            highlightthickness=0
        )
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)  # Reduced from 10,10 to 8,8
        
        # Results area
        results_frame = tk.Frame(main_frame, bg='#34495e', relief=tk.SUNKEN, bd=2)
        results_frame.pack(fill=tk.X, pady=(5, 0))  # Reduced from 10,0 to 5,0
        
        tk.Label(
            results_frame,
            text="Detection Results:",
            font=("Arial", 10, "bold"),  # Reduced from 12 to 10
            bg='#34495e',
            fg='#ecf0f1'
        ).pack(anchor=tk.W, padx=8, pady=(8, 3))  # Reduced padding from 10,10,5 to 8,8,3
        
        # Text widget for results
        self.results_text = tk.Text(
            results_frame,
            height=3,  # Reduced from 4 to give even more space to image
            font=("Arial", 9),  # Reduced font size from 10 to 9
            bg='#2c3e50',
            fg='#ecf0f1',
            relief=tk.FLAT,
            wrap=tk.WORD
        )
        self.results_text.pack(fill=tk.X, padx=8, pady=(0, 8))  # Reduced from 10,0,10 to 8,0,8
        
        # Bind hover effects
        self.bind_hover_effects()
        
    def bind_hover_effects(self):
        """Bind hover effects to buttons"""
        def on_enter(event):
            event.widget.configure(bg='#2980b9')
            
        def on_leave(event):
            if event.widget == self.load_btn:
                event.widget.configure(bg='#3498db')
            elif event.widget == self.predict_btn:
                event.widget.configure(bg='#27ae60')
            elif event.widget == self.reset_btn:
                event.widget.configure(bg='#e74c3c')  # Keep red color for clear functionality
        
        for btn in [self.load_btn, self.predict_btn, self.reset_btn]:
            btn.bind('<Enter>', on_enter)
            btn.bind('<Leave>', on_leave)
    
    def load_image(self):
        """Load an image from file"""
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            try:
                # Load and process image
                self.image_path = file_path
                self.original_image = cv2.imread(file_path)
                
                if self.original_image is None:
                    raise ValueError("Could not load image")
                
                # Convert BGR to RGB
                self.original_image = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB)
                
                # Display image
                self.display_image(self.original_image)
                
                # Enable buttons
                self.predict_btn.configure(state=tk.NORMAL)
                self.reset_btn.configure(state=tk.NORMAL)
                
                # Clear results
                self.results_text.delete(1.0, tk.END)
                self.results_text.insert(tk.END, "Image loaded successfully. Click 'Predict' to detect traffic signs.")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {e}")
    
    def display_image(self, image):
        """Display image on canvas"""
        # Get canvas dimensions
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width <= 1 or canvas_height <= 1:
            # Canvas not yet rendered, use default size
            canvas_width, canvas_height = 800, 600  # Increased from 600, 400
        
        # Calculate scaling factor
        img_height, img_width = image.shape[:2]
        scale_x = canvas_width / img_width
        scale_y = canvas_height / img_height
        scale = min(scale_x, scale_y, 1.0)  # Don't scale up
        
        # Resize image
        new_width = int(img_width * scale)
        new_height = int(img_height * scale)
        resized_image = cv2.resize(image, (new_width, new_height))
        
        # Convert to PIL Image
        pil_image = Image.fromarray(resized_image)
        self.photo = ImageTk.PhotoImage(pil_image)
        
        # Clear canvas and display image
        self.canvas.delete("all")
        x = (canvas_width - new_width) // 2
        y = (canvas_height - new_height) // 2
        self.canvas.create_image(x, y, anchor=tk.NW, image=self.photo)
        
        self.displayed_image = resized_image
    
    def predict_image(self):
        """Predict traffic signs in the image"""
        if self.original_image is None or self.model is None:
            messagebox.showerror("Error", "Please load an image and ensure model is available")
            return
        
        try:
            # Get current confidence threshold
            self.confidence = self.confidence_var.get()
            
            # Run prediction
            results = self.model(self.original_image, conf=self.confidence)
            
            # Process results
            self.process_results(results[0])
            
        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed: {e}")
    
    def process_results(self, result):
        """Process and display prediction results"""
        # Clear previous results
        self.results_text.delete(1.0, tk.END)
        
        if result.boxes is None or len(result.boxes) == 0:
            self.results_text.insert(tk.END, "No traffic signs detected with the current confidence threshold.")
            return
        
        # Get predictions
        boxes = result.boxes
        detections = []
        
        for box in boxes:
            # Get coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            confidence = box.conf[0].cpu().numpy()
            class_id = int(box.cls[0].cpu().numpy())
            class_name = self.model.names[class_id]
            
            detections.append({
                'class_name': class_name,
                'confidence': confidence,
                'bbox': [x1, y1, x2, y2]
            })
        
        # Sort by confidence
        detections.sort(key=lambda x: x['confidence'], reverse=True)
        
        # Display results
        self.results_text.insert(tk.END, f"Detected {len(detections)} traffic sign(s):\n\n")
        
        for i, detection in enumerate(detections, 1):
            conf_percent = detection['confidence'] * 100
            self.results_text.insert(tk.END, 
                f"{i}. {detection['class_name']} - Confidence: {conf_percent:.1f}%\n")
        
        # Draw bounding boxes on image
        self.draw_boxes(detections)
    
    def draw_boxes(self, detections):
        """Draw bounding boxes on the displayed image"""
        if self.displayed_image is None:
            return
        
        # Create a copy of the displayed image
        img_with_boxes = self.displayed_image.copy()
        
        # Colors for different classes
        colors = [
            (255, 0, 0),    # Red
            (0, 255, 0),    # Green
            (0, 0, 255),    # Blue
            (255, 255, 0),  # Yellow
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Cyan
            (255, 165, 0),  # Orange
            (128, 0, 128),  # Purple
        ]
        
        # Calculate scaling factor
        original_height, original_width = self.original_image.shape[:2]
        display_height, display_width = self.displayed_image.shape[:2]
        scale_x = display_width / original_width
        scale_y = display_height / original_height
        
        for i, detection in enumerate(detections):
            # Scale bounding box coordinates
            x1, y1, x2, y2 = detection['bbox']
            x1_scaled = int(x1 * scale_x)
            y1_scaled = int(y1 * scale_y)
            x2_scaled = int(x2 * scale_x)
            y2_scaled = int(y2 * scale_y)
            
            # Choose color
            color = colors[i % len(colors)]
            
            # Draw bounding box
            cv2.rectangle(img_with_boxes, (x1_scaled, y1_scaled), (x2_scaled, y2_scaled), color, 2)
            
            # Draw label background with smaller font
            label = f"{detection['class_name']} {detection['confidence']:.2f}"
            (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)  # Reduced font size from 0.6 to 0.5 and thickness from 2 to 1
            
            # Adjust label position to fit better
            label_y = max(y1_scaled - 5, label_height + 5)  # Ensure label doesn't go off screen
            cv2.rectangle(img_with_boxes, 
                         (x1_scaled, label_y - label_height - 5),
                         (x1_scaled + label_width + 5, label_y),
                         color, -1)
            
            # Draw label text with smaller font
            cv2.putText(img_with_boxes, label, (x1_scaled + 2, label_y - 2),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)  # Reduced font size and thickness
        
        # Display the image with boxes
        self.display_image(img_with_boxes)
    
    def reset_image(self):
        """Reset the image to original state"""
        self.original_image = None
        self.displayed_image = None
        self.photo = None
        self.image_path = None
        self.canvas.delete("all")
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, "Image cleared. Please load a new image.")
        self.predict_btn.configure(state=tk.DISABLED)
        self.reset_btn.configure(state=tk.DISABLED)

def main():
    root = tk.Tk()
    app = TrafficSignDetectorGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main() 