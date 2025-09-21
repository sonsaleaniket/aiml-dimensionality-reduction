"""
Advanced Dimensionality Reduction: PCA and t-SNE Explained in Detail
====================================================================

This comprehensive guide explores Principal Component Analysis (PCA) and t-Distributed 
Stochastic Neighbor Embedding (t-SNE) in detail, including mathematical foundations,
practical implementation, and interpretation guidelines.

Author: AI Assistant
Date: 2024
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.metrics import pairwise_distances
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class AdvancedDimensionalityReduction:
    """
    A comprehensive class for understanding and implementing PCA and t-SNE
    with detailed explanations and visualizations.
    """
    
    def __init__(self):
        self.pca_model = None
        self.tsne_model = None
        self.scaler = StandardScaler()
        self.explained_variance_ratio_ = None
        
    def create_sample_datasets(self):
        """
        Create multiple sample datasets to demonstrate different aspects
        of dimensionality reduction techniques.
        """
        datasets = {}
        
        # 1. Linear dataset (PCA should work well)
        X_linear, y_linear = make_blobs(n_samples=300, centers=4, n_features=3, 
                                       random_state=42, cluster_std=2)
        datasets['Linear'] = (X_linear, y_linear)
        
        # 2. Non-linear dataset (t-SNE should work better)
        X_circles, y_circles = make_circles(n_samples=300, noise=0.1, 
                                           factor=0.3, random_state=42)
        # Add a third dimension
        X_circles = np.column_stack([X_circles, np.random.normal(0, 0.1, X_circles.shape[0])])
        datasets['Non-linear (Circles)'] = (X_circles, y_circles)
        
        # 3. Moon-shaped dataset
        X_moons, y_moons = make_moons(n_samples=300, noise=0.1, random_state=42)
        X_moons = np.column_stack([X_moons, np.random.normal(0, 0.1, X_moons.shape[0])])
        datasets['Non-linear (Moons)'] = (X_moons, y_moons)
        
        # 4. High-dimensional dataset
        X_high_dim, y_high_dim = make_blobs(n_samples=200, centers=3, 
                                           n_features=10, random_state=42)
        datasets['High-dimensional'] = (X_high_dim, y_high_dim)
        
        return datasets
    
    def explain_pca_mathematics(self):
        """
        Detailed explanation of PCA mathematics and implementation.
        """
        print("=" * 80)
        print("PRINCIPAL COMPONENT ANALYSIS (PCA) - MATHEMATICAL FOUNDATION")
        print("=" * 80)
        
        print("\n1. WHAT IS PCA?")
        print("-" * 40)
        print("PCA is a linear dimensionality reduction technique that finds the directions")
        print("(principal components) of maximum variance in high-dimensional data.")
        print("It projects data onto a lower-dimensional subspace while preserving")
        print("as much variance as possible.")
        
        print("\n2. MATHEMATICAL STEPS:")
        print("-" * 40)
        print("Step 1: Standardize the data (mean=0, std=1)")
        print("        X_std = (X - μ) / σ")
        print()
        print("Step 2: Compute the covariance matrix")
        print("        C = (1/n) * X_std^T * X_std")
        print()
        print("Step 3: Find eigenvalues and eigenvectors of C")
        print("        C * v = λ * v")
        print("        where λ = eigenvalue, v = eigenvector")
        print()
        print("Step 4: Sort eigenvalues in descending order")
        print("        λ₁ ≥ λ₂ ≥ ... ≥ λₙ")
        print()
        print("Step 5: Select top k eigenvectors as principal components")
        print("        PC₁ = eigenvector with largest eigenvalue")
        print("        PC₂ = eigenvector with second largest eigenvalue")
        print()
        print("Step 6: Project data onto principal components")
        print("        Y = X_std * W")
        print("        where W is the matrix of selected eigenvectors")
        
        print("\n3. KEY CONCEPTS:")
        print("-" * 40)
        print("• Explained Variance Ratio: Proportion of variance explained by each PC")
        print("• Cumulative Variance: Total variance explained by first k components")
        print("• Principal Components: Orthogonal directions of maximum variance")
        print("• Eigenvalues: Measure of variance along each principal component")
        
        print("\n4. WHEN TO USE PCA:")
        print("-" * 40)
        print("✓ Linear relationships in data")
        print("✓ High-dimensional data with many features")
        print("✓ Data preprocessing before other ML algorithms")
        print("✓ Noise reduction")
        print("✓ Data visualization (2D/3D)")
        print("✗ Non-linear relationships")
        print("✗ When you need to preserve local structure")
    
    def explain_tsne_mathematics(self):
        """
        Detailed explanation of t-SNE mathematics and implementation.
        """
        print("\n" + "=" * 80)
        print("t-DISTRIBUTED STOCHASTIC NEIGHBOR EMBEDDING (t-SNE) - MATHEMATICAL FOUNDATION")
        print("=" * 80)
        
        print("\n1. WHAT IS t-SNE?")
        print("-" * 40)
        print("t-SNE is a non-linear dimensionality reduction technique that preserves")
        print("local structure and reveals non-linear relationships in data.")
        print("It's particularly good at visualizing high-dimensional data in 2D/3D.")
        
        print("\n2. MATHEMATICAL STEPS:")
        print("-" * 40)
        print("Step 1: Compute pairwise similarities in high-dimensional space")
        print("        p_{j|i} = exp(-||x_i - x_j||²/2σ_i²) / Σ exp(-||x_i - x_k||²/2σ_i²)")
        print("        where σ_i is chosen such that perplexity is achieved")
        print()
        print("Step 2: Symmetrize the probabilities")
        print("        p_{ij} = (p_{j|i} + p_{i|j}) / 2n")
        print()
        print("Step 3: Initialize low-dimensional points randomly")
        print("        Y = random initialization")
        print()
        print("Step 4: Compute pairwise similarities in low-dimensional space")
        print("        q_{ij} = (1 + ||y_i - y_j||²)⁻¹ / Σ (1 + ||y_i - y_k||²)⁻¹")
        print("        (using t-distribution with 1 degree of freedom)")
        print()
        print("Step 5: Minimize Kullback-Leibler divergence using gradient descent")
        print("        KL(P||Q) = Σ p_{ij} log(p_{ij}/q_{ij})")
        print("        Gradient: δKL/δy_i = 4Σ (p_{ij} - q_{ij})(y_i - y_j)(1 + ||y_i - y_j||²)⁻¹")
        
        print("\n3. KEY PARAMETERS:")
        print("-" * 40)
        print("• Perplexity (5-50): Controls number of neighbors, affects local vs global structure")
        print("• Learning Rate (10-1000): Step size in gradient descent")
        print("• Number of iterations: How long to run optimization")
        print("• Random state: For reproducible results")
        
        print("\n4. WHEN TO USE t-SNE:")
        print("-" * 40)
        print("✓ Non-linear relationships in data")
        print("✓ Data visualization and exploration")
        print("✓ Preserving local structure")
        print("✓ Clustering visualization")
        print("✗ Linear relationships (PCA is better)")
        print("✗ When you need to preserve global structure")
        print("✗ For preprocessing before other ML algorithms")
    
    def demonstrate_pca_detailed(self, X, y, dataset_name):
        """
        Demonstrate PCA with detailed analysis and visualizations.
        """
        print(f"\n{'='*60}")
        print(f"PCA ANALYSIS: {dataset_name}")
        print(f"{'='*60}")
        
        # Standardize data
        X_scaled = self.scaler.fit_transform(X)
        
        # Apply PCA
        self.pca_model = PCA()
        X_pca = self.pca_model.fit_transform(X_scaled)
        
        # Get explained variance ratios
        explained_variance_ratio = self.pca_model.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance_ratio)
        
        print(f"\nExplained Variance Ratios:")
        for i, ratio in enumerate(explained_variance_ratio):
            print(f"  PC{i+1}: {ratio:.4f} ({ratio*100:.2f}%)")
        
        print(f"\nCumulative Variance:")
        for i, cum_var in enumerate(cumulative_variance):
            print(f"  First {i+1} components: {cum_var:.4f} ({cum_var*100:.2f}%)")
        
        # Create comprehensive visualization
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'PCA Analysis: {dataset_name}', fontsize=16, fontweight='bold')
        
        # 1. Original data (3D if available)
        if X.shape[1] >= 3:
            ax = axes[0, 0]
            scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', alpha=0.7)
            ax.set_title('Original Data (First 2 Dimensions)')
            ax.set_xlabel('Feature 1')
            ax.set_ylabel('Feature 2')
            plt.colorbar(scatter, ax=ax)
        else:
            axes[0, 0].text(0.5, 0.5, 'Original Data\n(2D)', ha='center', va='center', 
                           transform=axes[0, 0].transAxes, fontsize=12)
            axes[0, 0].set_title('Original Data')
        
        # 2. PCA components
        ax = axes[0, 1]
        scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis', alpha=0.7)
        ax.set_title('PCA Components')
        ax.set_xlabel(f'PC1 ({explained_variance_ratio[0]*100:.1f}% variance)')
        ax.set_ylabel(f'PC2 ({explained_variance_ratio[1]*100:.1f}% variance)')
        plt.colorbar(scatter, ax=ax)
        
        # 3. Explained variance plot
        ax = axes[0, 2]
        ax.bar(range(1, len(explained_variance_ratio)+1), explained_variance_ratio, 
               alpha=0.7, color='skyblue')
        ax.plot(range(1, len(cumulative_variance)+1), cumulative_variance, 
                'ro-', linewidth=2, markersize=6)
        ax.set_title('Explained Variance')
        ax.set_xlabel('Principal Component')
        ax.set_ylabel('Variance Ratio')
        ax.legend(['Cumulative', 'Individual'])
        ax.grid(True, alpha=0.3)
        
        # 4. Component loadings (if 3D or higher)
        if X.shape[1] >= 3:
            ax = axes[1, 0]
            loadings = self.pca_model.components_[:2].T
            
            # Plot each loading vector separately
            for i in range(loadings.shape[0]):
                ax.quiver(0, 0, loadings[i, 0], loadings[i, 1], 
                         angles='xy', scale_units='xy', scale=1, alpha=0.7,
                         color=plt.cm.tab10(i))
            
            ax.set_xlim(-1, 1)
            ax.set_ylim(-1, 1)
            ax.set_title('Component Loadings')
            ax.set_xlabel('PC1')
            ax.set_ylabel('PC2')
            ax.grid(True, alpha=0.3)
            
            # Add feature labels
            feature_names = [f'Feature {i+1}' for i in range(min(X.shape[1], 3))]
            for i, feature in enumerate(feature_names):
                ax.annotate(feature, (loadings[i, 0], loadings[i, 1]), 
                           xytext=(5, 5), textcoords='offset points')
        else:
            axes[1, 0].text(0.5, 0.5, 'Component Loadings\n(Not available for 2D)', 
                           ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Component Loadings')
        
        # 5. Reconstruction error
        ax = axes[1, 1]
        n_components_range = range(1, min(X.shape[1], 6))
        reconstruction_errors = []
        
        for n_comp in n_components_range:
            pca_temp = PCA(n_components=n_comp)
            X_reduced = pca_temp.fit_transform(X_scaled)
            X_reconstructed = pca_temp.inverse_transform(X_reduced)
            mse = np.mean((X_scaled - X_reconstructed) ** 2)
            reconstruction_errors.append(mse)
        
        ax.plot(n_components_range, reconstruction_errors, 'bo-', linewidth=2, markersize=6)
        ax.set_title('Reconstruction Error')
        ax.set_xlabel('Number of Components')
        ax.set_ylabel('Mean Squared Error')
        ax.grid(True, alpha=0.3)
        
        # 6. Scree plot
        ax = axes[1, 2]
        ax.plot(range(1, len(explained_variance_ratio)+1), explained_variance_ratio, 
                'bo-', linewidth=2, markersize=6)
        ax.set_title('Scree Plot')
        ax.set_xlabel('Principal Component')
        ax.set_ylabel('Eigenvalue')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return X_pca, explained_variance_ratio
    
    def demonstrate_tsne_detailed(self, X, y, dataset_name, perplexity=30):
        """
        Demonstrate t-SNE with detailed analysis and visualizations.
        """
        print(f"\n{'='*60}")
        print(f"t-SNE ANALYSIS: {dataset_name}")
        print(f"{'='*60}")
        
        # Standardize data
        X_scaled = self.scaler.fit_transform(X)
        
        # Apply t-SNE with different perplexities
        perplexities = [5, 15, 30, 50] if X.shape[0] > 50 else [5, 15, 30]
        perplexities = [p for p in perplexities if p < X.shape[0] // 3]
        
        print(f"\nTesting different perplexity values: {perplexities}")
        
        # Create comprehensive visualization
        n_perplexities = len(perplexities)
        fig, axes = plt.subplots(2, n_perplexities, figsize=(5*n_perplexities, 10))
        if n_perplexities == 1:
            axes = axes.reshape(2, 1)
        fig.suptitle(f't-SNE Analysis: {dataset_name}', fontsize=16, fontweight='bold')
        
        for i, perp in enumerate(perplexities):
            # Apply t-SNE
            tsne = TSNE(n_components=2, perplexity=perp, random_state=42, max_iter=1000)
            X_tsne = tsne.fit_transform(X_scaled)
            
            # Plot results
            ax = axes[0, i]
            scatter = ax.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap='viridis', alpha=0.7)
            ax.set_title(f't-SNE (perplexity={perp})')
            ax.set_xlabel('t-SNE 1')
            ax.set_ylabel('t-SNE 2')
            plt.colorbar(scatter, ax=ax)
            
            # Plot without colors to see structure
            ax = axes[1, i]
            ax.scatter(X_tsne[:, 0], X_tsne[:, 1], alpha=0.6, s=20)
            ax.set_title(f'Structure (perplexity={perp})')
            ax.set_xlabel('t-SNE 1')
            ax.set_ylabel('t-SNE 2')
        
        plt.tight_layout()
        plt.show()
        
        # Use the best perplexity (usually 30)
        best_perplexity = min(30, X.shape[0] // 3)
        self.tsne_model = TSNE(n_components=2, perplexity=best_perplexity, 
                              random_state=42, max_iter=1000)
        X_tsne_final = self.tsne_model.fit_transform(X_scaled)
        
        print(f"\nUsing perplexity = {best_perplexity} for final analysis")
        
        return X_tsne_final
    
    def compare_methods(self, X, y, dataset_name):
        """
        Compare PCA and t-SNE side by side.
        """
        print(f"\n{'='*60}")
        print(f"COMPARISON: PCA vs t-SNE - {dataset_name}")
        print(f"{'='*60}")
        
        # Standardize data
        X_scaled = self.scaler.fit_transform(X)
        
        # Apply both methods
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        tsne = TSNE(n_components=2, perplexity=min(30, X.shape[0] // 3), 
                   random_state=42, max_iter=1000)
        X_tsne = tsne.fit_transform(X_scaled)
        
        # Create comparison plot
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle(f'PCA vs t-SNE Comparison: {dataset_name}', fontsize=16, fontweight='bold')
        
        # Original data
        ax = axes[0]
        if X.shape[1] >= 2:
            scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', alpha=0.7)
            ax.set_title('Original Data')
            ax.set_xlabel('Feature 1')
            ax.set_ylabel('Feature 2')
            plt.colorbar(scatter, ax=ax)
        else:
            ax.text(0.5, 0.5, 'Original Data\n(1D)', ha='center', va='center', 
                   transform=ax.transAxes, fontsize=12)
            ax.set_title('Original Data')
        
        # PCA
        ax = axes[1]
        scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis', alpha=0.7)
        ax.set_title(f'PCA\n({pca.explained_variance_ratio_[0]*100:.1f}% + {pca.explained_variance_ratio_[1]*100:.1f}% variance)')
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')
        plt.colorbar(scatter, ax=ax)
        
        # t-SNE
        ax = axes[2]
        scatter = ax.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap='viridis', alpha=0.7)
        ax.set_title('t-SNE\n(Preserves local structure)')
        ax.set_xlabel('t-SNE 1')
        ax.set_ylabel('t-SNE 2')
        plt.colorbar(scatter, ax=ax)
        
        plt.tight_layout()
        plt.show()
        
        # Print comparison summary
        print(f"\nCOMPARISON SUMMARY:")
        print(f"Dataset: {dataset_name}")
        print(f"Original dimensions: {X.shape[1]}")
        print(f"Reduced dimensions: 2")
        print(f"\nPCA:")
        print(f"  - Explained variance: {pca.explained_variance_ratio_[0]*100:.1f}% + {pca.explained_variance_ratio_[1]*100:.1f}%")
        print(f"  - Total variance: {(pca.explained_variance_ratio_[0] + pca.explained_variance_ratio_[1])*100:.1f}%")
        print(f"  - Best for: Linear relationships, noise reduction")
        print(f"\nt-SNE:")
        print(f"  - Preserves: Local structure and non-linear relationships")
        print(f"  - Best for: Data visualization, clustering visualization")
        print(f"  - Note: Distances between clusters may not be meaningful")
    
    def parameter_sensitivity_analysis(self, X, y):
        """
        Analyze the sensitivity of t-SNE to different parameters.
        """
        print(f"\n{'='*60}")
        print("t-SNE PARAMETER SENSITIVITY ANALYSIS")
        print(f"{'='*60}")
        
        X_scaled = self.scaler.fit_transform(X)
        
        # Test different perplexity values
        perplexities = [5, 10, 20, 30, 50]
        perplexities = [p for p in perplexities if p < X.shape[0] // 3]
        
        fig, axes = plt.subplots(2, len(perplexities), figsize=(4*len(perplexities), 8))
        if len(perplexities) == 1:
            axes = axes.reshape(2, 1)
        fig.suptitle('t-SNE Parameter Sensitivity Analysis', fontsize=16, fontweight='bold')
        
        for i, perp in enumerate(perplexities):
            # Apply t-SNE
            tsne = TSNE(n_components=2, perplexity=perp, random_state=42, max_iter=1000)
            X_tsne = tsne.fit_transform(X_scaled)
            
            # Plot with colors
            ax = axes[0, i]
            scatter = ax.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap='viridis', alpha=0.7)
            ax.set_title(f'Perplexity = {perp}')
            ax.set_xlabel('t-SNE 1')
            ax.set_ylabel('t-SNE 2')
            plt.colorbar(scatter, ax=ax)
            
            # Plot without colors
            ax = axes[1, i]
            ax.scatter(X_tsne[:, 0], X_tsne[:, 1], alpha=0.6, s=20)
            ax.set_title(f'Structure (perp={perp})')
            ax.set_xlabel('t-SNE 1')
            ax.set_ylabel('t-SNE 2')
        
        plt.tight_layout()
        plt.show()
        
        print(f"\nPERPLEXITY ANALYSIS:")
        print(f"Perplexity controls the number of neighbors considered for each point.")
        print(f"Lower values: Focus on local structure, may create many small clusters")
        print(f"Higher values: Consider more global structure, may merge clusters")
        print(f"Recommended range: 5-50, typically 30 works well")
    
    def run_comprehensive_analysis(self):
        """
        Run a comprehensive analysis on all sample datasets.
        """
        print("COMPREHENSIVE DIMENSIONALITY REDUCTION ANALYSIS")
        print("=" * 80)
        
        # Create sample datasets
        datasets = self.create_sample_datasets()
        
        # Explain mathematical foundations
        self.explain_pca_mathematics()
        self.explain_tsne_mathematics()
        
        # Analyze each dataset
        for name, (X, y) in datasets.items():
            print(f"\n{'='*80}")
            print(f"ANALYZING DATASET: {name}")
            print(f"Shape: {X.shape}, Classes: {len(np.unique(y))}")
            print(f"{'='*80}")
            
            # PCA analysis
            X_pca, explained_variance = self.demonstrate_pca_detailed(X, y, name)
            
            # t-SNE analysis
            X_tsne = self.demonstrate_tsne_detailed(X, y, name)
            
            # Comparison
            self.compare_methods(X, y, name)
            
            # Parameter sensitivity (only for larger datasets)
            if X.shape[0] > 50:
                self.parameter_sensitivity_analysis(X, y)
        
        # Final recommendations
        self.print_recommendations()
    
    def print_recommendations(self):
        """
        Print final recommendations for choosing between PCA and t-SNE.
        """
        print(f"\n{'='*80}")
        print("FINAL RECOMMENDATIONS")
        print(f"{'='*80}")
        
        print("\nWHEN TO USE PCA:")
        print("-" * 40)
        print("✓ Linear relationships in your data")
        print("✓ High-dimensional data preprocessing")
        print("✓ Noise reduction")
        print("✓ When you need to preserve global structure")
        print("✓ When you need interpretable components")
        print("✓ When computational efficiency is important")
        print("✓ Before other machine learning algorithms")
        
        print("\nWHEN TO USE t-SNE:")
        print("-" * 40)
        print("✓ Non-linear relationships in your data")
        print("✓ Data visualization and exploration")
        print("✓ When you need to preserve local structure")
        print("✓ Clustering visualization")
        print("✓ When you want to discover hidden patterns")
        print("✓ For exploratory data analysis")
        
        print("\nPARAMETER GUIDELINES:")
        print("-" * 40)
        print("PCA:")
        print("  • Choose number of components based on explained variance")
        print("  • Aim for 80-95% cumulative variance")
        print("  • Always standardize your data first")
        
        print("\nt-SNE:")
        print("  • Perplexity: 5-50 (typically 30)")
        print("  • Learning rate: 10-1000 (typically 200)")
        print("  • Iterations: 250-1000 (more for complex data)")
        print("  • Run multiple times with different random seeds")
        
        print("\nBEST PRACTICES:")
        print("-" * 40)
        print("1. Always standardize your data before applying either method")
        print("2. Use PCA first for linear data, t-SNE for non-linear")
        print("3. For visualization, t-SNE is often better")
        print("4. For preprocessing, PCA is usually preferred")
        print("5. Consider using both methods and comparing results")
        print("6. Remember: t-SNE distances between clusters are not meaningful")
        print("7. For high-dimensional data, consider UMAP as an alternative to t-SNE")


def main():
    """
    Main function to run the comprehensive analysis.
    """
    # Create the analysis object
    analyzer = AdvancedDimensionalityReduction()
    
    # Run comprehensive analysis
    analyzer.run_comprehensive_analysis()
    
    print(f"\n{'='*80}")
    print("ANALYSIS COMPLETE!")
    print("This comprehensive guide has demonstrated:")
    print("• Mathematical foundations of PCA and t-SNE")
    print("• Practical implementation and interpretation")
    print("• Parameter sensitivity analysis")
    print("• When to use each method")
    print("• Best practices and recommendations")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
