# Core3 class and domain balance

Before sampling: {'aircraft_boxes': 15044, 'person_boxes': 67872, 'truck_boxes': 2891, 'airport_images': 6431, 'general_images': 19214}.
After the cap-2 sampler: {'aircraft_boxes': 15591, 'person_boxes': 73588, 'truck_boxes': 5782, 'airport_images': 6497, 'general_images': 20975}.
Sampler length: 27472. Repeat histogram: {'1': 23818, '2': 1827}. Maximum repeat: 2.

Every training image remains in the epoch. Airport images and truck-positive images are repeated once, and no image is repeated more than that.
Positive class weights are omitted. In the current loss the positive term divides by the weight mass, so a single weight per class cancels.
