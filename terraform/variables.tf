variable "subscription_id" {
  description = "Azure subscription ID"
  type        = string
  sensitive   = true
}

variable "location" {
  description = "Azure region"
  type        = string
  default     = "East US"
}

variable "vm_size" {
  description = "Azure VM size"
  type        = string
  default     = "Standard_B1s"
}

variable "admin_username" {
  description = "Linux VM administrator username"
  type        = string
  default     = "kareem"
}

variable "ssh_public_key_path" {
  description = "Path to the SSH public key"
  type        = string
}

variable "aks_node_vm_size" {
  description = "VM size for AKS system node pool. Must be >=4 vCPU / >=4GB RAM; B-series not supported for system pools."
  type        = string
  default     = "Standard_D4s_v5"
}
