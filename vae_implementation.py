"""
VARIATIONAL AUTOENCODER IMPLEMENTATION
1.conda create -n vae_env python=3.9
2.conda activate vae_env
3.conda install pytorch torchvision -c pytorch
4.python -c "import torch; print(torch.__version__)"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

###############################################################################################
# 1. UNDERSTANDING THE CORE PROBLEM (Page 1-2)
###############################################################################################
"""
EQUATION FROM PDF: p_θ(x_i) - q_ϕ(x_i)  →  log[p_θ(x_i)/q_ϕ(x_i)]

Problem: We have true data distribution p_θ(x) and approximate distribution q_ϕ(x)
Goal: Measure how different they are using KL Divergence
"""

###############################################################################################
# 2. KL DIVERGENCE IMPLEMENTATION (Page 2-6)
###############################################################################################
"""
EQUATION : D_KL(p_θ||q_ϕ) = ∫ p_θ(x) log[p_θ(x)/q_ϕ(x)] dx

In VAE, we use REVERSE KL: D_KL(q_ϕ(z|x) || p_θ(z))
Why? Because p_θ(z|x) is intractable, so we approximate with q_ϕ(z|x)
"""

class VAE_With_KL_Explanation(nn.Module):
    """
    VAE Implementation
    """
    
    def __init__(self, input_size=784, hidden_size=400, latent_size=20):
        super(VAE_With_KL_Explanation, self).__init__()
        
        ###############################################
        # ENCODER: q_ϕ(z|x) - Equation from PDF Page 10
        ###############################################
        """
        Equation: q_ϕ(z|x) → We approximate true posterior p_θ(z|x)
        We use a neural network to learn parameters of q_ϕ(z|x)
        For Gaussian: q_ϕ(z|x) = N(z; μ_ϕ(x), σ_ϕ²(x)I)
        """
        
        # First layer: Convert 784 pixels to 400 hidden units
        # Equation: h1 = W1 * x + b1
        self.encoder_fc1 = nn.Linear(input_size, hidden_size)
        # W1 is weights matrix (400x784), b1 is bias vector (400x1)
        
        # Second layer: 400 → 400
        # Equation: h2 = W2 * h1 + b2
        self.encoder_fc2 = nn.Linear(hidden_size, hidden_size)
        
        # Output layer for μ (mean) -  we want to learn ϕ parameters
        # Equation: μ_ϕ(x) = W_μ * h2 + b_μ
        self.fc_mu = nn.Linear(hidden_size, latent_size)
        # μ_ϕ(x) is 20-dimensional vector (latent space mean)
        
        # Output layer for log(σ²) (log variance)
        # Equation: log(σ_ϕ²(x)) = W_logvar * h2 + b_logvar
        self.fc_logvar = nn.Linear(hidden_size, latent_size)
        # We use log variance for numerical stability (doesn't mention but important)
        
        ###############################################
        # DECODER: p_θ(x|z) - Page 9
        ###############################################
        """
        Equation: p_θ(x|z) = likelihood of data given latent variable
        Chain rule from PDF Page 7: P(x|z)P(z) = P(z,x)
        """
        
        # First layer: Convert latent z (20-dim) to hidden (400-dim)
        # Equation: h1' = W3 * z + b3
        self.decoder_fc1 = nn.Linear(latent_size, hidden_size)
        
        # Second layer: 400 → 400
        # Equation: h2' = W4 * h1' + b4
        self.decoder_fc2 = nn.Linear(hidden_size, hidden_size)
        
        # Output layer: Reconstruct input
        # Equation: x̂ = sigmoid(W5 * h2' + b5)
        self.decoder_out = nn.Linear(hidden_size, input_size)
        # Sigmoid because MNIST pixels are [0,1] (binary-like)
    
    ########################################################
    # 3. ENCODER: q_ϕ(z|x) - Learning approximate posterior
    ########################################################
    def encode(self, x):
        """
        IMPLEMENTS: q_ϕ(z|x) = Gaussian with learned μ and σ
        
        PDF Reference: Page 9-10
        Equation: q_ϕ(z|x) → approximate p_θ(z|x)
        
        Steps:
        1. Pass x through encoder network
        2. Output μ and log(σ²) parameters
        """
        # First layer with ReLU activation (non-linearity not but needed)
        # Equation: h1 = max(0, W1*x + b1)
        h1 = F.relu(self.encoder_fc1(x))
        # Why ReLU? Helps model learn complex patterns 
        
        # Second layer
        # Equation: h2 = max(0, W2*h1 + b2)
        h2 = F.relu(self.encoder_fc2(h1))
        
        # Output mean parameter μ
        # Equation: μ_ϕ(x) - the center of our Gaussian approximation
        mu = self.fc_mu(h2)
        # This is μ_ϕ(x) - tells us where in latent space to encode x
        
        # Output log variance parameter log(σ²)
        # We use log variance instead of σ for numerical stability
        log_var = self.fc_logvar(h2)
        # This is log(σ_ϕ²(x)) - tells us uncertainty of encoding
        
        return mu, log_var
    
    ########################################################
    # 4. REPARAMETERIZATION TRICK 
    ########################################################
    def reparameterize(self, mu, log_var):
        """
        Mathematical trick to make sampling differentiable

        Problem: Sampling z ~ q_ϕ(z|x) is NOT differentiable
        Solution: z = μ + σ * ε where ε ~ N(0, I) IS differentiable
        
        This is the key innovation that makes VAEs trainable!
        """
        # Step 1: Convert log variance to standard deviation
        # Equation: σ = exp(0.5 * log(σ²))
        std = torch.exp(0.5 * log_var)
        # Why 0.5? Because log(σ²) = 2*log(σ), so σ = exp(0.5*log(σ²))
        
        # Step 2: Sample random noise ε from standard normal
        # Equation: ε ~ N(0, I) - zero mean, unit variance
        eps = torch.randn_like(std)
        # randn_like creates tensor same shape as std with N(0,1) values
        
        # Step 3: Apply reparameterization trick
        # Equation: z = μ + σ ⊙ ε
        z = mu + eps * std
        # This is differentiable! Gradients can flow through μ and σ
        
        return z
    
    ########################################################
    # 5. DECODER: p_θ(x|z) - Reconstruct data from latent
    ########################################################
    def decode(self, z):
        """
        IMPLEMENTS: p_θ(x|z) - Probability of data given latent
        
        PDF Reference: Page 9, 14
        Equation: p_θ(x|z) = likelihood of x given z
        
        In practice: We output Bernoulli parameters for MNIST pixels
        """
        # First decoder layer
        # Equation: h1' = max(0, W3*z + b3)
        h1 = F.relu(self.decoder_fc1(z))
        
        # Second decoder layer
        # Equation: h2' = max(0, W4*h1' + b4)
        h2 = F.relu(self.decoder_fc2(h1))
        
        # Output layer with sigmoid
        # Equation: x̂ = σ(W5*h2' + b5) where σ is sigmoid
        reconstruction = torch.sigmoid(self.decoder_out(h2))
        # Sigmoid ensures output is between 0 and 1 (pixel probabilities)
        
        return reconstruction
    
    ########################################################
    # 6. COMPLETE FORWARD PASS
    ########################################################
    def forward(self, x):
        """
        Complete VAE forward pass connecting all PDF equations
        
        Steps:
        1. Encode: q_ϕ(z|x) = N(μ, σ²)  (PDF Page 10)
        2. Sample: z ~ q_ϕ(z|x)         (Reparameterized)
        3. Decode: p_θ(x|z)             (PDF Page 9)
        """
        # Step 1: Encode input to get q_ϕ(z|x) parameters
        # Equation: We're learning ϕ parameters for q_ϕ(z|x)
        mu, log_var = self.encode(x.view(-1, 784))
        # .view(-1, 784) flattens 28x28 images to 784-dimensional vectors
        
        # Step 2: Sample z using reparameterization trick
        z = self.reparameterize(mu, log_var)
        # This z is sampled from q_ϕ(z|x) but is differentiable
        
        # Step 3: Decode z to reconstruct x
        reconstruction = self.decode(z)
        # This is p_θ(x|z) - our model's guess of original input
        
        return reconstruction, mu, log_var
    
    #######################################################################
    # 7. LOSS FUNCTION: EVIDENCE LOWER BOUND (ELBO) - Page 12-14
    #######################################################################
    def loss_function(self, recon_x, x, mu, log_var):
        """
        IMPLEMENTS ELBO (page 13-14)
        
        Equation: log p_θ(x) ≥ E_q[log p_θ(x|z)] - D_KL(q_ϕ(z|x) || p_θ(z))
        
        Where:
        - E_q[log p_θ(x|z)] = Reconstruction loss (maximize likelihood)
        - D_KL(q_ϕ(z|x) || p_θ(z)) = Regularization (minimize KL divergence)
        """
        batch_size = x.size(0)  # Number of samples in batch
        
        #####################################################
        # PART 1: RECONSTRUCTION LOSS - Page 14, first term
        #####################################################
        """
        Equation: E_qϕ[log p_θ(x|z)]  (Page 14, "expected reconstruction error")
        
        For binary data (MNIST pixels between 0-1):
        log p_θ(x|z) = sum[x_i * log(x̂_i) + (1-x_i) * log(1-x̂_i)]
        
        Binary Cross Entropy = -log p_θ(x|z)
        So we minimize BCE = maximize log likelihood
        """
        # Flatten both tensors to compare pixel by pixel
        recon_x_flat = recon_x.view(batch_size, -1)  # Shape: [batch, 784]
        x_flat = x.view(batch_size, -1)             # Shape: [batch, 784]
        
        # Calculate Binary Cross Entropy (negative log likelihood)
        # Equation: BCE = -∑[x_i log(x̂_i) + (1-x_i) log(1-x̂_i)]
        reconstruction_loss = F.binary_cross_entropy(
            recon_x_flat,      # Predicted probabilities (x̂)
            x_flat,           # True binary values (x)
            reduction='sum'   # Sum over all pixels and samples
        ) / batch_size        # Average per sample
        
        #####################################################
        # PART 2: KL DIVERGENCE - Page 14, second term
        #####################################################
        """
        Equation: D_KL(q_ϕ(z|x) || p_θ(z))  (Page 14, "KL divergence")
        
        Where:
        - q_ϕ(z|x) = N(μ, σ²)  (our encoder's distribution)
        - p_θ(z) = N(0, I)     (prior - standard normal)
        
        Page 6: D_KL(q_ϕ||p_θ) = ∫ q_ϕ log[q_ϕ/p_θ] dz
        
        Closed form for Gaussians: 
        D_KL = 0.5 * ∑[σ² + μ² - 1 - log(σ²)]
        """
        # Implementation of KL divergence formula
        # Term by term explanation:
        # 1 + log_var - mu.pow(2) - log_var.exp()
        # = 1 + log(σ²) - μ² - σ²  (since log_var.exp() = σ²)
        # This matches: σ² + μ² - 1 - log(σ²) but with opposite sign
        
        # Calculate KL divergence for each latent dimension
        # Equation: KL = -0.5 * sum(1 + log(σ²) - μ² - σ²)
        kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
        kl_loss = kl_loss / batch_size  # Average per sample
        
        #####################################################
        # PART 3: TOTAL LOSS (Negative ELBO)
        #####################################################
        """
        Equation: ELBO = E_q[log p_θ(x|z)] - D_KL(q_ϕ(z|x) || p_θ(z))
        
        We want to MAXIMIZE ELBO
        So we MINIMIZE: -ELBO = -E_q[log p_θ(x|z)] + D_KL
        Which is: Total Loss = Reconstruction Loss + KL Loss
        
        Reconstruction Loss = -E_q[log p_θ(x|z)]
        KL Loss = D_KL(q_ϕ(z|x) || p_θ(z))
        """
        total_loss = reconstruction_loss + kl_loss
        
        return total_loss, reconstruction_loss, kl_loss

#####################################################
# 8. TRAINING FUNCTION WITH EXPLANATIONS
#####################################################
def train_vae(model, data_loader, epochs=10):
    """
    Training loop that explains what's happening at each step
    """
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print("="*70)
    print("TRAINING VAE - CONNECTING TO EQUATIONS")
    print("="*70)
    
    for epoch in range(epochs):
        model.train()  # Set model to training mode
        total_loss = 0
        total_recon = 0
        total_kl = 0
        
        for batch_idx, (data, _) in enumerate(data_loader):
            # Clear previous gradients
            optimizer.zero_grad()
            
            # Forward pass (implements PDF equations)
            # Step 1: Encode to q_ϕ(z|x) (PDF Page 10)
            # Step 2: Sample z via reparameterization
            # Step 3: Decode to p_θ(x|z) (PDF Page 9)
            recon_batch, mu, log_var = model(data)
            
            # Calculate loss (implements PDF Page 13-14)
            # ELBO = E[log p(x|z)] - D_KL(q(z|x) || p(z))
            loss, recon_loss, kl_loss = model.loss_function(
                recon_batch, data, mu, log_var
            )
            
            # Backward pass - calculate gradients
            # This is where the "learning" happens
            loss.backward()
            
            # Update weights - adjust ϕ and θ parameters
            optimizer.step()
            
            # Track losses for reporting
            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()
            
            # Print progress every 100 batches
            if batch_idx % 100 == 0:
                print(f"Batch {batch_idx}: Loss={loss.item():.2f} "
                      f"(Recon={recon_loss.item():.2f}, KL={kl_loss.item():.2f})")
        
        # Print epoch summary
        avg_loss = total_loss / len(data_loader)
        avg_recon = total_recon / len(data_loader)
        avg_kl = total_kl / len(data_loader)
        
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Total Loss (-ELBO): {avg_loss:.2f}")
        print(f"  Reconstruction: {avg_recon:.2f} (Maximize p(x|z))")
        print(f"  KL Divergence: {avg_kl:.2f} (Minimize D_KL)")
        print(f"  ELBO ≈ {-avg_loss:.2f} (Higher is better)")
        print("-"*50)
    
    return model

#######################################################
# 9. VISUALIZATION: SEEING THE MATHEMATICS IN ACTION
#######################################################
def demonstrate_vae_math(model, sample_data):
    """
    Show how the mathematical concepts work in practice
    """
    model.eval()  # Set to evaluation mode
    
    with torch.no_grad():  # No gradient calculation needed
        # Get a sample image
        x = sample_data[0:1]  # Just one image
        
        # Step 1: Encode to get q_ϕ(z|x) parameters
        mu, log_var = model.encode(x.view(1, -1))
        std = torch.exp(0.5 * log_var)
        
        print("\n" + "="*70)
        print("MATHEMATICAL CONCEPTS DEMONSTRATION")
        print("="*70)
        
        print(f"\n1. ENCODER OUTPUT q_ϕ(z|x):")
        print(f"   μ (mean): {mu[0][:5].numpy()} ...")  # First 5 dimensions
        print(f"   σ (std): {std[0][:5].numpy()} ...")
        print(f"   Interpretation: Input is encoded as Gaussian in latent space")
        
        print(f"\n2. KL DIVERGENCE CALCULATION:")
        print(f"   Prior p(z) = N(0, I) (standard normal)")
        print(f"   Posterior q(z|x) = N(μ, σ²)")
        print(f"   D_KL = 0.5 * Σ(σ² + μ² - 1 - log(σ²))")
        
        # Calculate KL manually for first dimension
        sigma_sq = std[0][0].item() ** 2
        mu_val = mu[0][0].item()
        kl_first_dim = 0.5 * (sigma_sq + mu_val**2 - 1 - np.log(sigma_sq))
        print(f"   Example for 1st dimension: {kl_first_dim:.4f}")
        
        # Generate new samples
        print(f"\n3. GENERATING FROM PRIOR p(z) = N(0, I):")
        z_prior = torch.randn(1, 20)  # Sample from N(0, I)
        generated = model.decode(z_prior)
        print(f"   Sampled z from N(0, I): {z_prior[0][:5].numpy()} ...")
        print(f"   Decoded to image with {generated.numel()} pixels")
        
        print(f"\n4. REPARAMETERIZATION TRICK:")
        print(f"   Without trick: z ∼ N(μ, σ²) ← NOT differentiable")
        print(f"   With trick: z = μ + σ * ε, ε ∼ N(0, I) ← IS differentiable")
        print(f"   This allows backpropagation through random sampling!")

#####################################################
# 10. MAIN EXECUTION
#####################################################
if __name__ == "__main__":
    # Create a simple dataset (MNIST-like)
    from torchvision import datasets, transforms
    
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    # Load a small subset for demonstration
    train_data = datasets.MNIST(
        './data', train=True, download=True, transform=transform
    )
    
    # Create data loader
    train_loader = torch.utils.data.DataLoader(
        train_data, batch_size=64, shuffle=True
    )
    
    # Initialize VAE
    print("\nInitializing VAE with mathematical understanding...")
    vae = VAE_With_KL_Explanation()
    
    # Train
    print("\nStarting training...")
    vae = train_vae_with_explanations(vae, train_loader, epochs=5)
    
    # Demonstrate mathematics
    sample_batch = next(iter(train_loader))[0]
    demonstrate_vae_math(vae, sample_batch)
    
    print("\n" + "="*70)
    print("="*70)
    print("\n1. KL Divergence:")
    print("   - D_KL measures difference between distributions")
    print("   - Using REVERSE KL: D_KL(q_ϕ(z|x) || p(z))")
    
    print("\n2. ELBO from Page 13-14:")
    print("   - ELBO = E[log p(x|z)] - D_KL(q(z|x) || p(z))")
    print("   - Maximizing ELBO = Good reconstruction + Regular latent space")
    
    print("\n3. I implemented ALL equations from PDF:")
    print("   - Encoder: q_ϕ(z|x) = N(μ_ϕ(x), σ_ϕ²(x))")
    print("   - Decoder: p_θ(x|z) = Bernoulli distribution")
    print("   - Loss: ELBO with reconstruction + KL terms")
    
    print("\n4. I added what's missing from VAE euqations note")
    print("   - Reparameterization trick (critical for training)")
    print("   - Neural network architecture (not in original math)")
    print("   - Practical implementation details")