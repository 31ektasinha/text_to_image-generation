from diffusers import StableDiffusionPipeline
import torch

def generate_image(prompt: str, output_path: str = "output.png"):
    # Load the pre-trained model from Hugging Face
    model_id = "runwayml/stable-diffusion-v1-5"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id, 
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    )
    pipe = pipe.to(device)

    # Generate image
    image = pipe(prompt).images[0]
    image.save(output_path)
    print(f"Image saved to {output_path}")

if __name__ == "__main__":
    user_prompt = input("Enter your text prompt: ")
    generate_image(user_prompt)
