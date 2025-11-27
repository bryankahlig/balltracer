# Import the InferencePipeline object
from inference import InferencePipeline
# Import the built in render_boxes sink for visualizing results
from inference.core.interfaces.stream.sinks import render_boxes

# initialize a pipeline object
pipeline = InferencePipeline.init(
    model_id="soccer-aqlb6/2", # Roboflow model to use
    video_reference="F:\Video\Michael Soccer\20251108 Celtic 13 vs Lightning\GX020003.MP4",
    on_prediction=render_boxes, # Function to run after each prediction
)
pipeline.start()
pipeline.join()