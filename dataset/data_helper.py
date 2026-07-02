import os
import json
import re
import numpy as np
from PIL import Image
import torch.utils.data as data
from transformers import BertTokenizer, AutoImageProcessor
from torchvision import transforms
import torch

class FieldParser:
    def __init__(
            self,
            args
    ):
        super().__init__()
        self.args = args
        self.dataset = args.dataset
        self.vit_feature_extractor = AutoImageProcessor.from_pretrained(args.vision_model)
        if self.args.train == 'train':
            self.transform = transforms.Compose([
                transforms.Resize(256),
                transforms.RandomCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406),
                                     (0.229, 0.224, 0.225))])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406),
                                     (0.229, 0.224, 0.225))])
        

    def _parse_image(self, img):
        pixel_values = self.vit_feature_extractor(img, return_tensors="pt").pixel_values
        return pixel_values[0] 

    # Modified clean_report to only keep MIMIC-CXR logic
    def clean_report(self, report):
        # clean MIMIC-CXR reports
        report_cleaner = lambda t: t.replace('\n', ' ').replace('__', '_').replace('__', '_').replace('__', '_') \
            .replace('__', '_').replace('__', '_').replace('__', '_').replace('__', '_').replace('  ', ' ') \
            .replace('  ', ' ').replace('  ', ' ').replace('  ', ' ').replace('  ', ' ').replace('  ', ' ') \
            .replace('..', '.').replace('..', '.').replace('..', '.').replace('..', '.').replace('..', '.') \
            .replace('..', '.').replace('..', '.').replace('..', '.').replace('1. ', '').replace('. 2. ', '. ') \
            .replace('. 3. ', '. ').replace('. 4. ', '. ').replace('. 5. ', '. ').replace(' 2. ', '. ') \
            .replace(' 3. ', '. ').replace(' 4. ', '. ').replace(' 5. ', '. ').replace(':', ' :') \
            .strip().lower().split('. ')
        
        sent_cleaner = lambda t: re.sub('[.,?;*!%^&_+()\[\]{}]', '', t.replace('"', '').replace('/', '')
                                        .replace('\\', '').replace("'", '').strip().lower())
        
        tokens = [sent_cleaner(sent) for sent in report_cleaner(report) if sent_cleaner(sent) != []]
        report = ' . '.join(tokens) + ' .' 
        return report

    def parse(self, features):
        
        to_return = {'id': f"{features['current_image_id']}+{features['previous_image_id']}"}
        

        current_image_id = features.get("current_image_id")
        to_return['current_image_id'] = current_image_id
        
        previous_image_id = features.get("previous_image_id")
        to_return['previous_image_id'] = previous_image_id

        report = features.get("reports", "")
        report = self.clean_report(report)
        to_return['input_text'] = report
        
        images1 = []
        images2 = []
        
        curr_paths = features['current_image_path']
        if isinstance(curr_paths, str):
            curr_paths = [curr_paths]
        
        for image_path in curr_paths:
            full_path = os.path.join(self.args.base_dir, image_path)
            with Image.open(full_path) as pil:
                array = np.array(pil, dtype=np.uint8)

                if array.shape[-1] != 3 or len(array.shape) != 3:
                    array = np.array(pil.convert("RGB"), dtype=np.uint8)
                image1 = self._parse_image(array)
                images1.append(image1)
        

        prev_paths = features['previous_image_path']
        if isinstance(prev_paths, str):
            prev_paths = [prev_paths]
        
        for image_path in prev_paths:
            full_path = os.path.join(self.args.base_dir, image_path)
            with Image.open(full_path) as pil:
                array = np.array(pil, dtype=np.uint8)

                if array.shape[-1] != 3 or len(array.shape) != 3:
                    array = np.array(pil.convert("RGB"), dtype=np.uint8)
                image2 = self._parse_image(array)
                images2.append(image2)
        

        to_return["image1"] = images1
        to_return["image2"] = images2
        
        return to_return


    def _process_single_image(self, image_path):

        with Image.open(os.path.join(self.args.base_dir, image_path)) as pil:
            array = np.array(pil, dtype=np.uint8)
            if array.shape[-1] != 3 or len(array.shape) != 3:
                array = np.array(pil.convert("RGB"), dtype=np.uint8)
            return self._parse_image(array)


    def transform_with_parse(self, inputs):
            return self.parse(inputs)


class ParseDataset(data.Dataset):
    def __init__(self, args, split='train'):
        self.args = args
        self.meta = json.load(open(args.annotation, 'r'))

        self.meta = self.meta[split]
        self.parser = FieldParser(args)

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, index):
        return self.parser.transform_with_parse(self.meta[index])


def create_datasets(args):
    train_dataset = ParseDataset(args, 'train')
    dev_dataset = ParseDataset(args, 'val')
    test_dataset = ParseDataset(args, 'test')
    return train_dataset, dev_dataset, test_dataset
