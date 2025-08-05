from ultralytics import YOLO

def load_and_print_classes():
    """
    Load the YOLOv8 model from traffic.pt and print its classes
    """
    try:
        # Load the YOLOv8 model
        model = YOLO('traffic.pt')
        
        # Print model information
        print("Model loaded successfully!")
        print(f"Model type: {type(model)}")
        
        # Get the model's class names
        if hasattr(model, 'names'):
            class_names = model.names
            print(f"\nNumber of classes: {len(class_names)}")
            print("\nClass names:")
            for class_id, class_name in class_names.items():
                print(f"  {class_id}: {class_name}")
        else:
            print("No class names found in the model")
            
        # Alternative way to get class names if the above doesn't work
        if hasattr(model, 'model') and hasattr(model.model, 'names'):
            class_names = model.model.names
            print(f"\nNumber of classes: {len(class_names)}")
            print("\nClass names:")
            for class_id, class_name in class_names.items():
                print(f"  {class_id}: {class_name}")
                
    except Exception as e:
        print(f"Error loading model: {e}")

if __name__ == "__main__":
    load_and_print_classes() 