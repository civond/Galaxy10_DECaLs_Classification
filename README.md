<h1>Galaxy10 DECaLS Classification</h1>

<div align="center">
    <img src="figures/classes.png">
</div>

<p>
    In this project, I used EfficientNetB0 to peform image classification on the <a href="https://github.com/henrysky/Galaxy10">Galaxy10 DECaLS</a> dataset in TensorFlow.  Training was performed by creating a custom sequential architecture based on a pretrained EfficientNetB0 (on imagenet weights) as a frozen feature extractor, with additional fully connected layers for task-specific learning. The purpose of this step is to train the task-specific layers without destablizing the pretrained features of the base model.
</p>
<p> 
   After several epochs of training, the task-specific layers reached an accuracy of approximately 58%. To further improve classification accuracy, the pre-trained base model weights were subsequently unfrozen and fine-tuned. This achieved an end accuracy of approximately 84%.
</p>

<div align="center">
    <img src="figures/initial_training.png" width=400px>
</div>
