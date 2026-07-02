import os
import json
import torch
import torch.nn as nn
import lightning.pytorch as pl
from transformers import LlamaForCausalLM, LlamaTokenizer
from evalcap.bleu.bleu import Bleu
from evalcap.rouge.rouge import Rouge
from evalcap.cider.cider import Cider
from evalcap.meteor.meteor import Meteor
from transformers import SwinModel
from lightning_tools.optim import config_optimizer
from peft import get_peft_model, LoraConfig, TaskType
import torch.nn.functional as F

class R2GenGPT(pl.LightningModule):
    
    def clean_report(self, report):

        import re
        

        report_cleaner = lambda t: t.replace('\n', ' ').replace('__', '_').replace('__', '_').replace('__', '_') \
            .replace('__', '_').replace('__', '_').replace('__', '_').replace('__', '_').replace('  ', ' ') \
            .replace('  ', ' ').replace('  ', ' ').replace('  ', ' ').replace('  ', ' ').replace('  ', ' ') \
            .replace('..', '.').replace('..', '.').replace('..', '.').replace('..', '.').replace('..', '.') \
            .replace('..', '.').replace('..', '.').replace('..', '.').replace('1. ', '').replace('. 2. ', '. ') \
            .replace('. 3. ', '. ').replace('. 4. ', '. ').replace('. 5. ', '. ').replace(' 2. ', '. ') \
            .replace(' 3. ', '. ').replace(' 4. ', '. ').replace(' 5. ', '. ').replace(':', ' :') \
            .strip().lower().split('. ')
            

        sent_cleaner = lambda t: re.sub(r'[.,?;*!%^&_+()\[\]{}]', '', t.replace('"', '').replace('/', '')
                             .replace('\\', '').replace("'", '').strip().lower())
        

        tokens = [sent_cleaner(sent) for sent in report_cleaner(report) if sent_cleaner(sent) != '']
        return ' . '.join(tokens) + ' .'  
    

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.save_hyperparameters(args)


        self.rag_root = getattr(args, 'rag_root_dir', '/R2GenGPT_change/RAG/Swin_Results')
        self.top_k = getattr(args, 'top_k', 1) 
        self.rag_maxllength = getattr(args, 'rag_max_length')
        print("RAG MaxLength", self.rag_maxllength)
        
        self.rag_cache = {} 
        
        print(f"RAG Configuration: Using Top-{self.top_k} results from {self.rag_root}")

        

        print(f'Loading vision encoder:{args.vision_model}')
        self.visual_encoder = SwinModel.from_pretrained(args.vision_model)
        if args.vis_use_lora:
            peft_config_visual = LoraConfig(
                                    r=args.vis_r,
                                    lora_alpha=args.vis_alpha,
                                    target_modules=["query", "value"],
                                    lora_dropout=args.lora_dropout,
                                    bias="none",
                                    modules_to_save=["classifier"],
                                )
            self.visual_encoder = get_peft_model(self.visual_encoder, peft_config_visual)
            self.visual_encoder.print_trainable_parameters()
            print('Loading vision encoder with LoRA -- Done')
        elif args.freeze_vm:
            for name, param in self.visual_encoder.named_parameters():
                param.requires_grad = False
            print(f'Loading Frozen vision encoder:{args.vision_model} -- Done')
        else:
            print(f'Loading Trainable vision encoder:{args.vision_model} -- Done')

        print('Loading LLAMA')
        

        print("Loading pre-computed patch correspondence map...")
        self.correspondence_map = torch.load("/patch_correspondences_one_to_one.pt") 
        print("Correspondence map loaded.")
        
        self.llama_tokenizer = LlamaTokenizer.from_pretrained(args.llama_model, use_fast=False)
        self.llama_tokenizer.pad_token_id = 0
        if args.low_resource:
            self.llama_model = LlamaForCausalLM.from_pretrained(
                args.llama_model,
                torch_dtype=torch.float16,
                load_in_8bit=True,
                device_map="auto"
            )
        else:
            self.llama_model = LlamaForCausalLM.from_pretrained(
                args.llama_model,
                torch_dtype=torch.float16,
            )
         
        if args.llm_use_lora:
            self.embed_tokens = self.llama_model.get_input_embeddings()
            peft_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM, inference_mode=False, r=args.llm_r, lora_alpha=args.llm_alpha, lora_dropout=args.lora_dropout
            )
            self.llama_model = get_peft_model(self.llama_model, peft_config)
            self.llama_model.print_trainable_parameters()
            print('Loading LLAMA LoRA Done')         
        else:
            self.embed_tokens = self.llama_model.get_input_embeddings()
            for name, param in self.llama_model.named_parameters():
                param.requires_grad = False
            print('Loading LLAMA Done')
            

        self.diff_weights = nn.Parameter(torch.randn(1, 2048), requires_grad=True)
        self.diff_bias = nn.Parameter(torch.zeros(1, 2048), requires_grad=True)
        self.learnable = nn.Parameter(0.02 * torch.randn(3, 2048), requires_grad=True)            
            

        self.cross_attention_aligner = nn.MultiheadAttention(
            embed_dim=self.llama_model.config.hidden_size,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )

        self.representation_loss_weight = 0.1  
        self.cross_attention_loss_weight = 0.1 
        

        self.temperature = 0.07          
            
        self.llama_proj = nn.Linear(self.visual_encoder.num_features, self.llama_model.config.hidden_size)
        self.layer_norm = nn.LayerNorm(self.llama_model.config.hidden_size)
        self.end_sym = args.end_sym
        

        self.prompt = (
            "You are an expert radiologist. "
            "1. Analyze the visual differences between the Previous and Current images to identify actual interval changes (e.g., improvement, deterioration, or stability). "
            "2. Review the provided 'Reference Change Reports' retrieved from similar cases. "
            "3. CRITICAL STEP: Verify the reference content against the actual visual evidence. "
            "   - Adopt the professional terminology and phrasing from the reference ONLY IF it matches the visual findings. "
            "   - DISCARD any findings in the reference that contradict the images. "
            "4. Generate a factual longitudinal report based strictly on your visual analysis."
        )
        
        
        self.rag_proj = nn.Sequential(
            nn.Linear(self.llama_model.config.hidden_size, self.llama_model.config.hidden_size),
            nn.LayerNorm(self.llama_model.config.hidden_size),
            nn.GELU(),
            nn.Linear(self.llama_model.config.hidden_size, self.llama_model.config.hidden_size)
        )
        
        
        self.val_step_outputs = []
        self.test_step_outputs = []
        self.val_score = 0.0

        if args.delta_file is not None:
            state_dict = torch.load(args.delta_file, weights_only=False, map_location=torch.device(f'cuda:{torch.cuda.current_device()}'))['model']
            self.load_state_dict(state_dict=state_dict, strict=False)
            print(f'Load checkpoint from {args.delta_file}')

    def _get_rag_reports(self, split, id_list):

        if split not in self.rag_cache:

            split_folder_map = {
                'train': 'Train',
                'val':   'Val',
                'test':  'Test'
            }
            folder_name = split_folder_map.get(split, split.capitalize())
            

            file_name = f"top{self.top_k}.json"
            

            json_path = os.path.join(self.rag_root, folder_name, file_name)
            
            print(f"[RAG] Loading {split} data from: {json_path} ...")
            
            if not os.path.exists(json_path):

                raise FileNotFoundError(f"RAG file not found: {json_path}. Please check your 'rag_root' path.")
                
            with open(json_path, 'r', encoding='utf-8') as f:
                self.rag_cache[split] = json.load(f)
            
            print(f"[RAG] Successfully loaded {split} DB. Total keys: {len(self.rag_cache[split])}")


        db = self.rag_cache[split]
        reports = []


        for raw_id in id_list:

            key = str(raw_id)
            

            val = db.get(key, None)
            
            if val is None:

                reports.append("") 
                
            elif isinstance(val, str):
                reports.append(val)
                
            elif isinstance(val, list) and len(val) > 0:
                reports.append(str(val[0]))
                
            else:
                reports.append("")

        return reports
    

    def score(self, ref, hypo):
        """
        ref, dictionary of reference sentences (id, sentence)
        hypo, dictionary of hypothesis sentences (id, sentence)
        score, dictionary of scores
        """
        scorers = [
            (Bleu(4), ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"]),
            (Rouge(), "ROUGE_L"),
            (Meteor(), "METEOR"),
            (Cider(), "CIDEr")
        ]
        final_scores = {}
        for scorer, method in scorers:
            score, scores = scorer.compute_score(ref, hypo)
            if type(score) == list:
                for m, s in zip(method, score):
                    final_scores[m] = s
            else:
                final_scores[method] = score
        return final_scores


    def encode_img(self, images):
        
        image_embeds = []
        for image in images:
            device = image.device
            if self.hparams.global_only:
                image_embed = self.visual_encoder(image)['pooler_output'].unsqueeze(1).to(device)
            else:
                image_embed = self.visual_encoder(image)['last_hidden_state'].to(device)
            image_embeds.append(image_embed)
            
        image_embeds = torch.stack(image_embeds).mean(0)

        inputs_llama = self.llama_proj(image_embeds)
        
        device = images[0].device if isinstance(images, list) and len(images) > 0 else image.device
        atts_llama = torch.ones(inputs_llama.size()[:-1], dtype=torch.long).to(device)
        return inputs_llama, atts_llama

    
    def prompt_wrap(self, prev_embeds, curr_embeds, diff_embeds, atts_img, report_inputs=None):

        batch_size = prev_embeds.shape[0]
        device = prev_embeds.device

        prompt = f'Human: <previousImg><ImageHere></previousImg> <currentImg><ImageHere></currentImg> <report><ReportHere></report> {self.prompt} \nAssistant:'
        

        parts = prompt.split('<ImageHere>')
        p_visual_start = parts[0]                
        p_visual_mid = parts[1]                  
        rest_text = parts[2]                     
        
        subparts = rest_text.split('<ReportHere>')
        p_before_report = subparts[0]           
        p_after_report_raw = subparts[1]        

        split_report_close = p_after_report_raw.partition("</report>")
        p_close_report = split_report_close[1]   
        p_instructions = split_report_close[2]  


        def get_text_embeds(text):
            if not text: 
                return torch.empty(batch_size, 0, prev_embeds.shape[-1], device=device)
            tokens = self.llama_tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
            return self.embed_tokens(tokens.input_ids).expand(batch_size, -1, -1)

        p_visual_start_embeds = get_text_embeds(p_visual_start)
        p_visual_mid_embeds = get_text_embeds(p_visual_mid)
        p_before_report_embeds = get_text_embeds(p_before_report)
        p_close_report_embeds = get_text_embeds(p_close_report)
        p_instructions_embeds = get_text_embeds(p_instructions)


        if report_inputs:
            report_embeds = self.embed_tokens(report_inputs.input_ids)
            report_mask = report_inputs.attention_mask[:batch_size]
        else:
            report_embeds = torch.empty(batch_size, 0, prev_embeds.shape[-1], device=device)
            report_mask = torch.ones(batch_size, 0, dtype=torch.long).to(device)

        learnable_prompt = self.learnable.unsqueeze(0).expand(batch_size, -1, -1).to(device)
        
        
        wrapped_img_embeds = torch.cat([
            p_visual_start_embeds,  
            prev_embeds,            
            p_visual_mid_embeds,    
            curr_embeds,            
            
            p_before_report_embeds, 
            report_embeds,          
            p_close_report_embeds,  

            diff_embeds,            
            
            p_instructions_embeds,  
            learnable_prompt        
        ], dim=1)
        

        def make_ones_mask(embeds):
            return torch.ones(batch_size, embeds.shape[1], dtype=torch.long).to(device)

        wrapped_atts_img = torch.cat([
            make_ones_mask(p_visual_start_embeds),
            make_ones_mask(prev_embeds),
            make_ones_mask(p_visual_mid_embeds),
            make_ones_mask(curr_embeds),
            
            make_ones_mask(p_before_report_embeds),
            report_mask,           
            make_ones_mask(p_close_report_embeds),

            make_ones_mask(diff_embeds),
            
            make_ones_mask(p_instructions_embeds),
            make_ones_mask(learnable_prompt)
        ], dim=1)
        
        return wrapped_img_embeds, wrapped_atts_img
    


    def forward(self, samples):
        image1 = samples["image1"]
        image2 = samples["image2"]

        ids = samples["id"]

        retrieved_raw = self._get_rag_reports('train', ids)

        
        cleaned_reports = [self.clean_report(r) for r in retrieved_raw]

        
        report_inputs = self.llama_tokenizer(
            cleaned_reports,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.rag_maxllength,
            add_special_tokens=False
        ).to(image1[0].device)
        
        img_embeds1, atts_img1 = self.encode_img(image1)
        img_embeds2, atts_img2 = self.encode_img(image2)

        
        img_embeds1 = self.layer_norm(img_embeds1)
        img_embeds2 = self.layer_norm(img_embeds2)
        
        aligned_embeds2, _ = self.cross_attention_aligner(img_embeds2, img_embeds1, img_embeds1)
        
        diff = (img_embeds1 - aligned_embeds2) * self.diff_weights + self.diff_bias
        
        atts_img = torch.logical_or(atts_img1, atts_img2).long()
        img_embeds, atts_img = self.prompt_wrap(img_embeds1, aligned_embeds2, diff, atts_img, report_inputs)

        self.llama_tokenizer.padding_side = "right"
        text = [t + self.end_sym for t in samples["input_text"]]

        to_regress_tokens = self.llama_tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.hparams.max_length,
            add_special_tokens=False
        ).to(image1[0].device)

        targets = to_regress_tokens.input_ids.masked_fill(
            to_regress_tokens.input_ids == 0, -100
        )

        empty_targets = (
            torch.ones([atts_img.shape[0], atts_img.shape[1]+1],
                    dtype=torch.long).to(image1[0].device).fill_(-100)  
        )
        targets = torch.cat([empty_targets, targets], dim=1)

        batch_size = img_embeds.shape[0]
        bos = torch.ones([batch_size, 1],
                         dtype=to_regress_tokens.input_ids.dtype,
                         device=to_regress_tokens.input_ids.device) * self.llama_tokenizer.bos_token_id
        bos_embeds = self.embed_tokens(bos)
        atts_bos = atts_img[:, :1]

        to_regress_embeds = self.embed_tokens(to_regress_tokens.input_ids)
        inputs_embeds = torch.cat([bos_embeds, img_embeds, to_regress_embeds], dim=1)
        attention_mask = torch.cat([atts_bos, atts_img, to_regress_tokens.attention_mask], dim=1)

        outputs = self.llama_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            return_dict=True,
            labels=targets,
        )
        loss = outputs.loss
        
        
        return {
            "generation_loss": loss,
            "img_embeds1_raw": img_embeds1,
            "img_embeds2_raw": img_embeds2,
            "aligned_embeds": aligned_embeds2,
            "target_embeds_for_cross_align": img_embeds1,
        }

        
        
    def _compute_representation_align_loss(self, img_embeds1, img_embeds2, one_to_one_maps_batch):

        img_embeds1_norm = F.normalize(img_embeds1, dim=-1)
        img_embeds2_norm = F.normalize(img_embeds2, dim=-1)


        sim_1_to_2 = torch.bmm(img_embeds1_norm, img_embeds2_norm.transpose(1, 2)) / self.temperature


        batch_size, num_patches, _ = sim_1_to_2.shape
        

        loss_1_to_2 = F.cross_entropy(
            sim_1_to_2.reshape(batch_size * num_patches, num_patches),
            one_to_one_maps_batch.reshape(batch_size * num_patches)
        )
        

        sim_2_to_1 = sim_1_to_2.transpose(1, 2)



        identity_labels = torch.arange(num_patches, device=sim_1_to_2.device).unsqueeze(0).expand(batch_size, -1)
        
        loss_2_to_1 = F.cross_entropy(
            sim_2_to_1.reshape(batch_size * num_patches, num_patches),
            identity_labels.reshape(batch_size * num_patches)
        )
        
        alignment_loss = (loss_1_to_2 + loss_2_to_1) / 2.0
        return alignment_loss


    def _compute_cross_attention_align_loss(self, aligned_query, original_key):

        query_norm = F.normalize(aligned_query, dim=-1)
        key_norm = F.normalize(original_key, dim=-1)
        sim_matrix = torch.matmul(query_norm, key_norm.transpose(-1, -2)) / self.temperature

        batch_size, num_patches, _ = sim_matrix.shape
        labels = torch.arange(num_patches, device=sim_matrix.device).unsqueeze(0).expand(batch_size, -1)

        logits = sim_matrix.reshape(-1, num_patches)
        labels = labels.reshape(-1)

        loss = F.cross_entropy(logits, labels)
        return loss   


    def training_step(self, batch, batch_idx):

        outputs = self(batch)

        generation_loss = outputs['generation_loss']
        
        img_embeds1_raw = outputs['img_embeds1_raw']
        img_embeds2_raw = outputs['img_embeds2_raw']
        
        current_ids = batch['current_image_id']
        previous_ids = batch['previous_image_id']


        one_to_one_maps = [] 

        for cid, pid in zip(current_ids, previous_ids):
            key = f"{cid}+{pid}"

            mapping_tensor = self.correspondence_map[key] 
            one_to_one_maps.append(mapping_tensor)


        one_to_one_maps_batch = torch.stack(one_to_one_maps, dim=0).to(img_embeds1_raw.device)


        representation_align_loss = self._compute_representation_align_loss(
            img_embeds1_raw,
            img_embeds2_raw,
            one_to_one_maps_batch  
        )
        
        
        aligned_embeds = outputs['aligned_embeds']
        target_embeds_for_cross_align = outputs['target_embeds_for_cross_align']


        cross_attention_align_loss = self._compute_cross_attention_align_loss(
            aligned_embeds, 
            target_embeds_for_cross_align
        )
        
        
        total_loss = (
            generation_loss + 
            self.representation_loss_weight * representation_align_loss +
            self.cross_attention_loss_weight * cross_attention_align_loss
        )


        self.log_dict({
            'train_loss': total_loss,
            'gen_loss': generation_loss,
            'repr_align_loss': representation_align_loss,
            'cross_attn_align_loss': cross_attention_align_loss
        }, prog_bar=True, on_step=True, on_epoch=False, sync_dist=True)
        
        
        return total_loss



    def save_checkpoint(self, eval_res):
        current_epoch, global_step = self.trainer.current_epoch, self.trainer.global_step
        param_grad_dic = {
            k: v.requires_grad for (k, v) in self.named_parameters() if v.requires_grad
        }
        state_dict = self.state_dict()
        for k in list(state_dict.keys()):
            if k not in param_grad_dic.keys():
                del state_dict[k]
        save_obj = {
            "model": state_dict,
            "config": self.hparams,
            "epoch": current_epoch,
            "step":global_step
        }
        os.makedirs(os.path.join(self.hparams.savedmodel_path, 'checkpoints'), exist_ok=True)
        save_to = os.path.join(
            self.hparams.savedmodel_path, 'checkpoints',
            "checkpoint_epoch{}_step{}_bleu{:3f}_cider{:3f}.pth".format(current_epoch, global_step, eval_res['Bleu_4'], eval_res['CIDEr']),
        )
        self.print("Saving checkpoint at step {} to {}.".format(global_step, save_to))
        torch.save(save_obj, save_to)
    
    def validation_step(self, samples, batch_idx):
        self.llama_tokenizer.padding_side = "right"
        to_regress_tokens = self.llama_tokenizer(
            samples['input_text'],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.hparams.max_length,
            add_special_tokens=False
        )

        image1 = samples["image1"]
        image2 = samples["image2"]

        ids = samples["id"]

        retrieved_raw = self._get_rag_reports('val', ids)

        cleaned_reports = [self.clean_report(r) for r in retrieved_raw]

        report_inputs = self.llama_tokenizer(
            cleaned_reports,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.rag_maxllength,
            add_special_tokens=False
        ).to(image1[0].device)
        
        img_embeds1, atts_img1 = self.encode_img(image1)
        img_embeds2, atts_img2 = self.encode_img(image2)

        img_embeds1 = self.layer_norm(img_embeds1)
        img_embeds2 = self.layer_norm(img_embeds2)
        
        aligned_embeds2, _ = self.cross_attention_aligner(img_embeds2, img_embeds1, img_embeds1)
        
        diff = (img_embeds1 - aligned_embeds2) * self.diff_weights + self.diff_bias
        
        atts_img = torch.logical_or(atts_img1, atts_img2).long()
        img_embeds, atts_img = self.prompt_wrap(img_embeds1, aligned_embeds2, diff, atts_img, report_inputs)

        batch_size = img_embeds.shape[0]
        bos = torch.ones([batch_size, 1],
                         dtype=atts_img.dtype,
                         device=atts_img.device) * self.llama_tokenizer.bos_token_id
        bos_embeds = self.embed_tokens(bos)
        atts_bos = atts_img[:, :1]

        inputs_embeds = torch.cat([bos_embeds, img_embeds], dim=1)
        attention_mask = torch.cat([atts_bos, atts_img], dim=1)

        outputs = self.llama_model.generate(
            inputs_embeds=inputs_embeds,
            num_beams=self.hparams.beam_size,
            do_sample=self.hparams.do_sample,
            min_new_tokens=self.hparams.min_new_tokens,
            max_new_tokens=self.hparams.max_new_tokens,
            repetition_penalty=self.hparams.repetition_penalty,
            length_penalty=self.hparams.length_penalty,
            temperature=self.hparams.temperature,
        )
        hypo = [self.decode(i) for i in outputs]
        ref = [self.decode(i) for i in to_regress_tokens['input_ids']]
        self.val_step_outputs.append({"hypo": hypo, "ref": ref, "id": samples["id"]})
        return hypo, ref
    
    def decode(self, output_token):
        if output_token[0] == 0:  
            output_token = output_token[1:]
        if output_token[0] == 1:  
            output_token = output_token[1:]
        output_text = self.llama_tokenizer.decode(output_token, add_special_tokens=False)
        output_text = output_text.split('</s>')[0].strip()
        output_text = output_text.replace('<unk>', '')
        return output_text

    def on_validation_epoch_end(self):
        ref, hypo, ids = [], [], []
        for i in self.val_step_outputs:
            ref.extend(i['ref'])
            hypo.extend(i['hypo'])
            ids.extend(i['id'])

        ref = {k:[v] for k, v in zip(ids, ref)}
        hypo = {k:[v] for k, v in zip(ids, hypo)}
        eval_res = self.score(ref=ref,hypo=hypo)
        self.log_dict(eval_res, sync_dist=True, logger=True)

        result_folder = os.path.join(self.hparams.savedmodel_path, 'result')
        os.makedirs(result_folder, exist_ok=True)
        current_epoch, global_step = self.trainer.current_epoch, self.trainer.global_step
        json.dump(hypo, open(os.path.join(result_folder, f"result_{current_epoch}_{global_step}" + '.json'), 'w'))
        json.dump(ref, open(os.path.join(result_folder, 'refs.json'), 'w'))
        self.print(eval_res)

        val_score = 0
        for score_type, weight in zip(self.hparams.scorer_types, self.hparams.weights):
            val_score += eval_res[score_type] * weight

        if self.trainer.local_rank == 0:
            if val_score > self.val_score:
                self.save_checkpoint(eval_res)
                self.val_score = val_score
        self.val_step_outputs.clear()


    def test_step(self, samples, batch_idx):
        self.llama_tokenizer.padding_side = "right"
        to_regress_tokens = self.llama_tokenizer(
            samples['input_text'],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.hparams.max_length,
            add_special_tokens=False
        )

        image1 = samples["image1"]
        image2 = samples["image2"]
  
        ids = samples["id"]
        
        retrieved_raw = self._get_rag_reports('test', ids)

        cleaned_reports = [self.clean_report(r) for r in retrieved_raw]        
          
        report_inputs = self.llama_tokenizer(
            cleaned_reports,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.rag_maxllength,
            add_special_tokens=False
        ).to(image1[0].device)

        img_embeds1, atts_img1 = self.encode_img(image1)
        img_embeds2, atts_img2 = self.encode_img(image2)

        img_embeds1 = self.layer_norm(img_embeds1)
        img_embeds2 = self.layer_norm(img_embeds2)
        
        aligned_embeds2, _ = self.cross_attention_aligner(img_embeds2, img_embeds1, img_embeds1)
        
        diff = (img_embeds1 - aligned_embeds2) * self.diff_weights + self.diff_bias

        atts_img = torch.logical_or(atts_img1, atts_img2).long()
        img_embeds, atts_img = self.prompt_wrap(img_embeds1, aligned_embeds2, diff, atts_img, report_inputs)
        

        batch_size = img_embeds.shape[0]
        bos = torch.ones([batch_size, 1],
                         dtype=atts_img.dtype,
                         device=atts_img.device) * self.llama_tokenizer.bos_token_id
        bos_embeds = self.embed_tokens(bos)
        atts_bos = atts_img[:, :1]

        inputs_embeds = torch.cat([bos_embeds, img_embeds], dim=1)
        attention_mask = torch.cat([atts_bos, atts_img], dim=1)

        outputs = self.llama_model.generate(
            inputs_embeds=inputs_embeds,
            num_beams=self.hparams.beam_size,
            do_sample=self.hparams.do_sample,
            min_new_tokens=self.hparams.min_new_tokens,
            max_new_tokens=self.hparams.max_new_tokens,
            repetition_penalty=self.hparams.repetition_penalty,
            length_penalty=self.hparams.length_penalty,
            temperature=self.hparams.temperature,
        )
        hypo = [self.decode(i) for i in outputs]
        ref = [self.decode(i) for i in to_regress_tokens['input_ids']]
        self.test_step_outputs.append({"hypo": hypo, "ref": ref, "id": samples["id"]})
        return hypo, ref


    def on_test_epoch_end(self):
        """
        This function is called at the end of the test epoch.
        It is recommended to test on single device to ensure each sample/batch gets evaluated exactly once. This is helpful to make sure benchmarking for research papers is done the right way. Otherwise, in a multi-device setting, samples could occur duplicated when DistributedSampler is used, for eg. with strategy="ddp". It replicates some samples on some devices to make sure all devices have same batch size in case of uneven inputs.
        """
        ref, hypo, ids = [], [], []
        for i in self.test_step_outputs:
            ref.extend(i['ref'])
            hypo.extend(i['hypo'])
            ids.extend(i['id'])

        ref = {k:[v] for k, v in zip(ids, ref)}
        hypo = {k:[v] for k, v in zip(ids, hypo)}
        eval_res = self.score(ref=ref,hypo=hypo)

        result_folder = os.path.join(self.hparams.savedmodel_path, 'result')
        os.makedirs(result_folder, exist_ok=True)
        json.dump(hypo, open(os.path.join(result_folder, f"01test_result.json"), 'w'))
        json.dump(ref, open(os.path.join(result_folder, '01test_refs.json'), 'w'))
        self.print(f"Test result of {self.hparams.delta_file}: {eval_res}")
    

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=self.hparams.max_epochs, eta_min=1e-6)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def get_progress_bar_dict(self):
        
        items = super().get_progress_bar_dict()
        items.pop("v_num", None)
        return items

    def optimizer_zero_grad(self, epoch, batch_idx, optimizer):
        optimizer.zero_grad()
    